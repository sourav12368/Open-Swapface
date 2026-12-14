use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use crossbeam_channel::{bounded, Sender};
use image::{imageops::FilterType, ImageBuffer, Rgb};

use swapface_core::{
    get_vram_used_mb, resize_bgr, FrameProcessContext, GalleryStore, ImageBgr, Interpolation,
    JobKind, SwapEngine, HARD_VRAM_CAP_MB,
};

use crate::jobs::{JobEvent, VideoJobHandle, VideoJobStats, VideoSwapRequest};
use crate::mux::{
    build_encode_args, compute_trim_window, finalize_and_mux, preflight_video_encoder,
    stage_temp_path_in_output_dir,
};
use crate::probe::{hidden_command, is_ts_container, probe_video_info, VideoInfo};

const PIPELINE_CHANNEL_CAP: usize = 4;

fn read_exact_or_clean_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..]) {
            Ok(0) => {
                if read_total == 0 {
                    return Ok(false);
                }
                anyhow::bail!(
                    "Truncated video frame from decoder: read {} of {} expected bytes before EOF",
                    read_total,
                    buf.len()
                );
            }
            Ok(n) => read_total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("Failed reading decoded video frame from ffmpeg"),
        }
    }
    Ok(true)
}

fn build_decode_args(
    input_path: &Path,
    info: &VideoInfo,
    dec_w: u32,
    dec_h: u32,
    target_fps: f64,
    auto_rotate: bool,
    use_hw_decode: bool,
    trim_start: Option<f64>,
    trim_dur: Option<f64>,
) -> Vec<String> {
    let mut args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
    ];
    if !auto_rotate {
        args.push("-noautorotate".to_string());
    }
    if is_ts_container(input_path) {
        args.extend(["-fflags".to_string(), "+genpts+discardcorrupt".to_string()]);
    }
    if use_hw_decode {
        args.extend(["-hwaccel".to_string(), "cuda".to_string()]);
    }
    if let Some(ss) = trim_start {
        args.extend(["-ss".to_string(), format!("{ss:.6}")]);
    }
    if let Some(dur) = trim_dur {
        args.extend(["-t".to_string(), format!("{dur:.6}")]);
    }
    args.extend([
        "-i".to_string(),
        input_path.to_string_lossy().into_owned(),
    ]);

    let mut vf_parts: Vec<String> = Vec::new();
    if info.is_interlaced {
        vf_parts.push("yadif".to_string());
    }
    vf_parts.push("setpts=PTS-STARTPTS".to_string());
    vf_parts.push(format!("fps={target_fps:.6}:round=near"));
    if is_ts_container(input_path) || dec_w != info.width || dec_h != info.height {
        vf_parts.push(format!("scale={dec_w}:{dec_h}:flags=bicubic"));
    }

    args.extend([
        "-vf".to_string(),
        vf_parts.join(","),
        "-an".to_string(),
        "-sn".to_string(),
        "-dn".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "bgr24".to_string(),
        "pipe:1".to_string(),
    ]);
    args
}

fn upscale_bgr_lanczos3(img: &ImageBgr, dst_w: u32, dst_h: u32) -> Result<ImageBgr> {
    let src_buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width as u32, img.height as u32, img.data.clone())
            .context("Failed to wrap ImageBgr for Lanczos3 upscale")?;
    // `image::imageops::resize` processes each of the 3 channels independently, so BGR layout is preserved.
    let resized = image::imageops::resize(&src_buf, dst_w, dst_h, FilterType::Lanczos3);
    Ok(ImageBgr::new(dst_w as usize, dst_h as usize, resized.into_raw())?)
}

fn make_preview_rgb(frame_bgr: &ImageBgr, max_w: usize) -> (Vec<u8>, u32, u32) {
    let preview = if frame_bgr.width > max_w && frame_bgr.width > 0 {
        let new_h = ((frame_bgr.height as f64 * max_w as f64) / frame_bgr.width as f64)
            .round()
            .max(2.0) as usize;
        resize_bgr(frame_bgr, max_w, new_h, Interpolation::Linear)
    } else {
        frame_bgr.clone()
    };
    let mut rgb = Vec::with_capacity(preview.data.len());
    for px in preview.data.chunks_exact(3) {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    (rgb, preview.width as u32, preview.height as u32)
}

fn compute_steady_metrics(
    frame_times_ms: &[f64],
    proc_times_ms: &[f64],
) -> (f64, f64, f64, f64) {
    if frame_times_ms.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let start_idx = if frame_times_ms.len() > 10 {
        10
    } else if frame_times_ms.len() > 1 {
        1
    } else {
        0
    };

    let slice = &frame_times_ms[start_idx..];
    let mean_ms = slice.iter().sum::<f64>() / slice.len() as f64;
    let steady_fps = if mean_ms > 0.0 {
        1000.0 / mean_ms
    } else {
        0.0
    };

    let mut sorted = slice.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = (((sorted.len() - 1) as f64) * 0.95).round() as usize;
    let p95_ms = sorted[p95_idx.min(sorted.len() - 1)];

    let proc_slice = if proc_times_ms.len() > start_idx {
        &proc_times_ms[start_idx..]
    } else {
        proc_times_ms
    };
    let proc_mean_ms = if proc_slice.is_empty() {
        0.0
    } else {
        proc_slice.iter().sum::<f64>() / proc_slice.len() as f64
    };

    (steady_fps, mean_ms, p95_ms, proc_mean_ms)
}

/// Start an asynchronous 3-stage bounded video face-swap job (`Decode -> Infer -> Encode` + atomic mux).
pub fn start_video_job(
    engine: Arc<Mutex<SwapEngine>>,
    gallery: Option<Arc<GalleryStore>>,
    req: VideoSwapRequest,
    events: Sender<JobEvent>,
) -> Result<VideoJobHandle> {
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let finished_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_flag);
    let finished_worker = Arc::clone(&finished_flag);

    let _ = events.send(JobEvent::Queued);

    let join_handle = std::thread::Builder::new()
        .name("oswf-video-job".to_string())
        .spawn(move || {
            let res = run_video_job_inner(
                engine,
                gallery,
                req,
                &events,
                &cancel_worker,
            );
            match &res {
                Err(err) => {
                    if cancel_worker.load(Ordering::SeqCst) {
                        let _ = events.send(JobEvent::Cancelled);
                    } else {
                        let _ = events.send(JobEvent::Failed {
                            error: err.to_string(),
                        });
                    }
                }
                Ok(_) => {}
            }
            finished_worker.store(true, Ordering::SeqCst);
            res
        })
        .context("Failed to spawn video job thread")?;

    Ok(VideoJobHandle::new(cancel_flag, finished_flag, join_handle))
}

/// Run the video swap pipeline synchronously on the calling thread (also used by `start_video_job`).
pub fn run_video_job_sync(
    engine: Arc<Mutex<SwapEngine>>,
    gallery: Option<Arc<GalleryStore>>,
    req: VideoSwapRequest,
    events: &Sender<JobEvent>,
    cancel_flag: &AtomicBool,
) -> Result<VideoJobStats> {
    let _ = events.send(JobEvent::Queued);
    let res = run_video_job_inner(engine, gallery, req, events, cancel_flag);
    if let Err(err) = &res {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = events.send(JobEvent::Cancelled);
        } else {
            let _ = events.send(JobEvent::Failed {
                error: err.to_string(),
            });
        }
    }
    res
}

fn run_video_job_inner(
    engine: Arc<Mutex<SwapEngine>>,
    gallery: Option<Arc<GalleryStore>>,
    req: VideoSwapRequest,
    events: &Sender<JobEvent>,
    cancel_flag: &AtomicBool,
) -> Result<VideoJobStats> {
    let t_wall_start = Instant::now();
    let opts = &req.video_options;

    if !req.input_path.is_file() {
        anyhow::bail!("Input video does not exist: {}", req.input_path.display());
    }

    let (ffmpeg, ffprobe, profile, vram_cap_mb) = {
        let mut eng = engine
            .lock()
            .map_err(|_| anyhow::anyhow!("SwapEngine mutex poisoned"))?;
        let cfg = eng.config().clone();
        let ffmpeg = cfg
            .find_ffmpeg()
            .context("ffmpeg executable not found (checked OPEN_SWAPFACE_FFMPEG, scripts/ffmpeg/bin, PATH)")?;
        let ffprobe = cfg
            .find_ffprobe()
            .context("ffprobe executable not found (checked OPEN_SWAPFACE_FFPROBE, scripts/ffmpeg/bin, PATH)")?;
        eng.reset_temporal();
        eng.prepare_for_pipeline(&req.swap_params);
        let prof = eng.vram_manager().profile();
        let cap = eng.vram_manager().effective_vram_cap_mb();
        (ffmpeg, ffprobe, prof, cap)
    };

    let info = probe_video_info(&ffprobe, &req.input_path)?;
    let target_fps = match opts.fps_limit {
        Some(lim) if lim.is_finite() && lim > 0.0 => info.fps.min(lim).clamp(1.0, 240.0),
        _ => info.fps,
    };

    let (mut dec_w, mut dec_h) = if opts.auto_rotate && info.rotation.abs() % 180 == 90 {
        (info.height, info.width)
    } else {
        (info.width, info.height)
    };
    dec_w = (dec_w & !1).max(2);
    dec_h = (dec_h & !1).max(2);

    let (out_w, out_h) = if opts.upscale_2x {
        (dec_w * 2, dec_h * 2)
    } else {
        (dec_w, dec_h)
    };

    let (trim_start, trim_dur) = compute_trim_window(opts, info.duration_s);
    let effective_dur = match trim_dur {
        Some(d) => d,
        None => match trim_start {
            Some(s) => (info.duration_s - s).max(0.0),
            None => info.duration_s,
        },
    };
    let expected_total_frames = if trim_start.is_none()
        && trim_dur.is_none()
        && (target_fps - info.fps).abs() < 0.01
        && info.total_frames > 0
    {
        info.total_frames
    } else {
        (effective_dur * target_fps).round().max(1.0) as u64
    };

    let restorer_active = req.swap_params.restoration_enabled
        && profile.restorer_allowed
        && req.swap_params.restoration_strength > 0.001;
    let allow_hw_decode = opts.use_hw_decode
        && (vram_cap_mb > HARD_VRAM_CAP_MB || !restorer_active)
        && info.codec_name.eq_ignore_ascii_case("h264");

    let encoder = preflight_video_encoder(&ffmpeg, opts, profile.nvenc_preset);
    let tmp_video = stage_temp_path_in_output_dir(&req.output_path, "vid", "mp4")?;

    let mut peak_vram_mb = get_vram_used_mb(0);
    let mut frame_times_ms: Vec<f64> = Vec::with_capacity(expected_total_frames as usize);
    let mut proc_times_ms: Vec<f64> = Vec::with_capacity(expected_total_frames as usize);
    let mut first_frame_process_ms = 0.0f64;
    let mut decoded_frames = 0u64;
    let mut faces_swapped_total = 0u64;
    let mut max_running_progress_pct = 0.0f32;
    let hw_decode_used = Arc::new(AtomicBool::new(allow_hw_decode));

    let pipeline_res: Result<()> = (|| -> Result<()> {
        let (dec_tx, dec_rx) = bounded::<Vec<u8>>(PIPELINE_CHANNEL_CAP);
        let (enc_tx, enc_rx) = bounded::<Vec<u8>>(PIPELINE_CHANNEL_CAP);

        let ffmpeg_dec = ffmpeg.clone();
        let ffmpeg_enc = ffmpeg.clone();
        let input_path = req.input_path.clone();
        let tmp_video_enc = tmp_video.clone();
        let hw_dec_flag = Arc::clone(&hw_decode_used);
        let info_ref = &info;
        let enc_choice_ref = &encoder;
        let engine_ref = &engine;
        let req_ref = &req;

        std::thread::scope(|scope| -> Result<()> {
            // Stage 1: Decode thread (with CPU auto-retry if -hwaccel cuda decodes 0 frames)
            let decode_handle = scope.spawn(move || -> Result<()> {
                let frame_bytes = (dec_w as usize) * (dec_h as usize) * 3;
                let mut try_hw = allow_hw_decode;

                for attempt in 0..2 {
                    hw_dec_flag.store(try_hw, Ordering::SeqCst);
                    let dec_args = build_decode_args(
                        &input_path,
                        info_ref,
                        dec_w,
                        dec_h,
                        target_fps,
                        req_ref.video_options.auto_rotate,
                        try_hw,
                        trim_start,
                        trim_dur,
                    );

                    let mut child = hidden_command(&ffmpeg_dec)
                        .args(&dec_args)
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn()
                        .context("Failed to spawn ffmpeg decoder")?;

                    let stdout = child.stdout.take().context("Decoder stdout missing")?;
                    let stderr = child.stderr.take().context("Decoder stderr missing")?;
                    let stderr_thread = std::thread::spawn(move || {
                        let mut s = String::new();
                        let mut r = BufReader::new(stderr);
                        let _ = r.read_to_string(&mut s);
                        s
                    });

                    let mut reader = BufReader::with_capacity(frame_bytes.min(4 * 1024 * 1024), stdout);
                    let mut count = 0u64;
                    let mut read_err: Option<anyhow::Error> = None;

                    loop {
                        if cancel_flag.load(Ordering::SeqCst) {
                            let _ = child.kill();
                            break;
                        }
                        let mut buf = vec![0u8; frame_bytes];
                        match read_exact_or_clean_eof(&mut reader, &mut buf) {
                            Ok(true) => {
                                count += 1;
                                if dec_tx.send(buf).is_err() {
                                    let _ = child.kill();
                                    break;
                                }
                            }
                            Ok(false) => break,
                            Err(e) => {
                                read_err = Some(e);
                                let _ = child.kill();
                                break;
                            }
                        }
                    }

                    let status = child.wait().context("Failed waiting on ffmpeg decoder")?;
                    let stderr_text = stderr_thread.join().unwrap_or_default();

                    if cancel_flag.load(Ordering::SeqCst) {
                        anyhow::bail!("Cancelled");
                    }

                    if count == 0 && try_hw && attempt == 0 {
                        tracing::warn!(
                            "CUDA hwdecode yielded 0 frames ({}); retrying on CPU decoder",
                            stderr_text.trim()
                        );
                        try_hw = false;
                        continue;
                    }

                    if let Some(err) = read_err {
                        return Err(err);
                    }
                    if !status.success() {
                        anyhow::bail!(
                            "ffmpeg decoder exited with {:?}: {}",
                            status.code(),
                            stderr_text.trim()
                        );
                    }
                    if count == 0 {
                        anyhow::bail!("Decoder produced 0 frames for {}", input_path.display());
                    }
                    return Ok(());
                }
                Ok(())
            });

            // Stage 3: Encode thread
            let encode_handle = scope.spawn(move || -> Result<()> {
                let enc_args = build_encode_args(
                    out_w,
                    out_h,
                    target_fps,
                    enc_choice_ref,
                    req_ref.video_options.cq_or_crf,
                    &tmp_video_enc,
                );
                let mut child = hidden_command(&ffmpeg_enc)
                    .args(&enc_args)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .context("Failed to spawn ffmpeg encoder")?;

                let stdin = child.stdin.take().context("Encoder stdin missing")?;
                let stderr = child.stderr.take().context("Encoder stderr missing")?;
                let stderr_thread = std::thread::spawn(move || {
                    let mut s = String::new();
                    let mut r = BufReader::new(stderr);
                    let _ = r.read_to_string(&mut s);
                    s
                });

                let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, stdin);
                let mut write_err: Option<anyhow::Error> = None;

                while let Ok(frame_bytes) = enc_rx.recv() {
                    if cancel_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    if let Err(e) = writer.write_all(&frame_bytes) {
                        write_err = Some(anyhow::Error::from(e).context("Failed writing raw frame to ffmpeg encoder"));
                        break;
                    }
                }
                let _ = writer.flush();
                drop(writer);

                if cancel_flag.load(Ordering::SeqCst) {
                    let _ = child.kill();
                }

                let status = child.wait().context("Failed waiting on ffmpeg encoder")?;
                let stderr_text = stderr_thread.join().unwrap_or_default();

                if cancel_flag.load(Ordering::SeqCst) {
                    anyhow::bail!("Cancelled");
                }
                if let Some(err) = write_err {
                    return Err(err);
                }
                if !status.success() {
                    anyhow::bail!(
                        "ffmpeg encoder ({}) exited with {:?}: {}",
                        enc_choice_ref.codec,
                        status.code(),
                        stderr_text.trim()
                    );
                }
                Ok(())
            });

            // Stage 2: Inference & postprocess on scope main thread
            let infer_res: Result<()> = (|| -> Result<()> {
                let mut last_preview_emit = Instant::now() - std::time::Duration::from_secs(1);
                let infer_start = Instant::now();

                while let Ok(raw_bgr) = dec_rx.recv() {
                    if cancel_flag.load(Ordering::SeqCst) {
                        anyhow::bail!("Cancelled");
                    }
                    let frame_t0 = Instant::now();
                    let mut frame_img = ImageBgr::new(dec_w as usize, dec_h as usize, raw_bgr)?;

                    let t_proc0 = Instant::now();
                    let stats = {
                        let mut eng = engine_ref
                            .lock()
                            .map_err(|_| anyhow::anyhow!("SwapEngine mutex poisoned"))?;
                        let ctx = FrameProcessContext {
                            source_id: req_ref.source_id.as_deref(),
                            source_face_index: req_ref.source_face_index,
                            params: &req_ref.swap_params,
                            face_mappings: &req_ref.face_mappings,
                            use_temporal: true,
                            live_fast: false,
                        };
                        eng.process_frame(&mut frame_img, &ctx)?
                    };
                    let proc_ms = t_proc0.elapsed().as_secs_f64() * 1000.0;

                    if decoded_frames == 0 {
                        first_frame_process_ms = proc_ms;
                    }
                    faces_swapped_total += stats.faces_swapped as u64;
                    peak_vram_mb = peak_vram_mb.max(stats.vram_used_mb).max(get_vram_used_mb(0));

                    let out_frame = if req_ref.video_options.upscale_2x {
                        upscale_bgr_lanczos3(&frame_img, out_w, out_h)?
                    } else {
                        frame_img
                    };

                    let (preview_rgb, preview_w, preview_h) =
                        if req_ref.video_options.live_preview
                            && (decoded_frames == 0
                                || last_preview_emit.elapsed().as_millis() >= 66)
                        {
                            last_preview_emit = Instant::now();
                            let (rgb, pw, ph) = make_preview_rgb(&out_frame, 480);
                            (Some(rgb), pw, ph)
                        } else {
                            (None, 0, 0)
                        };

                    if enc_tx.send(out_frame.data).is_err() {
                        anyhow::bail!("Encoder channel closed unexpectedly");
                    }

                    let frame_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;
                    frame_times_ms.push(frame_ms);
                    proc_times_ms.push(proc_ms);
                    decoded_frames += 1;

                    let raw_pct = (decoded_frames as f32 / expected_total_frames.max(1) as f32) * 99.0;
                    let progress_pct = raw_pct.min(99.0);
                    max_running_progress_pct = max_running_progress_pct.max(progress_pct);

                    let elapsed_s = infer_start.elapsed().as_secs_f64().max(1e-6);
                    let running_fps = decoded_frames as f64 / elapsed_s;

                    let _ = events.send(JobEvent::Processing {
                        progress_pct,
                        processed_frames: decoded_frames,
                        total_frames: expected_total_frames.max(decoded_frames),
                        fps: running_fps,
                        preview_rgb,
                        preview_w,
                        preview_h,
                    });
                }
                Ok(())
            })();

            drop(enc_tx);
            drop(dec_rx);

            let dec_res = decode_handle
                .join()
                .map_err(|_| anyhow::anyhow!("Decode thread panicked"))?;
            let enc_res = encode_handle
                .join()
                .map_err(|_| anyhow::anyhow!("Encode thread panicked"))?;

            infer_res?;
            dec_res?;
            enc_res?;
            Ok(())
        })?;

        Ok(())
    })();

    if let Err(err) = pipeline_res {
        let _ = fs::remove_file(&tmp_video);
        return Err(err);
    }

    if cancel_flag.load(Ordering::SeqCst) {
        let _ = fs::remove_file(&tmp_video);
        anyhow::bail!("Cancelled");
    }

    // Immediately emit Finalizing at 99.5% after enc_proc.wait() (NEVER stalls at 99.9%).
    let t_fin = Instant::now();
    let _ = events.send(JobEvent::Finalizing {
        progress_pct: 99.5,
        message: "Saving audio & finishing file...".to_string(),
    });

    finalize_and_mux(
        &ffmpeg,
        &tmp_video,
        &req.input_path,
        &req.output_path,
        &info,
        opts,
    )?;
    let finalizing_gap_ms = t_fin.elapsed().as_secs_f64() * 1000.0;

    let out_info = probe_video_info(&ffprobe, &req.output_path)?;
    peak_vram_mb = peak_vram_mb.max(get_vram_used_mb(0));
    let wall_ms = t_wall_start.elapsed().as_secs_f64() * 1000.0;
    let (steady_fps, mean_frame_ms, p95_frame_ms, process_only_mean_ms) =
        compute_steady_metrics(&frame_times_ms, &proc_times_ms);

    if let Some(store) = gallery {
        let _ = store.record(
            JobKind::Video,
            req.output_path.to_string_lossy().into_owned(),
            None,
            Some(faces_swapped_total),
            Some((wall_ms * 100.0).round() / 100.0),
            Some(out_info.width),
            Some(out_info.height),
            req.source_label.clone(),
        );
    }

    let stats = VideoJobStats {
        wall_ms,
        first_frame_process_ms,
        steady_fps,
        mean_frame_ms,
        p95_frame_ms,
        process_only_mean_ms,
        peak_vram_mb,
        decoded_frames,
        output_frames: out_info.total_frames,
        output_duration_s: out_info.duration_s,
        has_audio: out_info.has_audio,
        max_running_progress_pct,
        final_progress_pct: 100.0,
        finalizing_gap_ms,
        encoder_used: encoder.codec,
        hw_decode_used: hw_decode_used.load(Ordering::SeqCst),
        width: out_info.width,
        height: out_info.height,
        faces_swapped_total,
    };

    let _ = events.send(JobEvent::Completed {
        progress_pct: 100.0,
        output_path: req.output_path,
        stats: stats.clone(),
    });

    Ok(stats)
}
