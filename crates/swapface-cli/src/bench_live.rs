//! `bench-live`: time the swap engine per frame, the way the Live tab and the Player use it.
//!
//! Frames are decoded into memory before timing starts, and nothing is encoded, so the numbers
//! describe the engine alone: what the user feels as responsiveness.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use swapface_core::{
    get_vram_used_mb, AppConfig, FrameProcessContext, ImageBgr, StageTimings, SwapEngine,
    SwapParams,
};
use swapface_video::{load_image_bgr, probe_video_info};

use crate::configure_profile;

pub struct BenchLiveArgs {
    pub video: PathBuf,
    pub source: PathBuf,
    pub mode: String,
    pub frames: usize,
    pub warmup: usize,
    pub restore: bool,
    pub profile: String,
    pub json: Option<PathBuf>,
}

#[derive(Serialize)]
struct BenchLiveReport {
    platform: String,
    execution_provider: String,
    profile: String,
    mode: String,
    restore: bool,
    video: String,
    width: usize,
    height: usize,
    frames_timed: usize,
    warmup_frames: usize,
    fps: f64,
    ms_mean: f64,
    ms_p50: f64,
    ms_p95: f64,
    ms_max: f64,
    first_frame_ms: f64,
    faces_swapped_frames: usize,
    stage_means_ms: StageTimings,
    peak_vram_mb: f32,
}

fn resolve(repo_root: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() || p.exists() {
        p.to_path_buf()
    } else {
        repo_root.join(p)
    }
}

/// Decode up to `max_frames` frames of `video` into BGR images via an ffmpeg rawvideo pipe.
fn decode_frames(cfg: &AppConfig, video: &Path, max_frames: usize) -> Result<Vec<ImageBgr>> {
    let ffmpeg = cfg.find_ffmpeg().context("ffmpeg not found")?;
    let ffprobe = cfg.find_ffprobe().context("ffprobe not found")?;
    let info = probe_video_info(&ffprobe, video)?;
    let (w, h) = (info.width as usize, info.height as usize);

    let mut child = swapface_platform::tools::hidden_command(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(video)
        .args(["-frames:v", &max_frames.to_string()])
        .args(["-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to start {}", ffmpeg.display()))?;

    let mut stdout = child.stdout.take().context("ffmpeg stdout missing")?;
    let frame_bytes = w * h * 3;
    let mut frames = Vec::with_capacity(max_frames);
    loop {
        let mut buf = vec![0u8; frame_bytes];
        match stdout.read_exact(&mut buf) {
            Ok(()) => frames.push(ImageBgr::new(w, h, buf)?),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        if frames.len() >= max_frames {
            break;
        }
    }
    let _ = child.wait();
    if frames.is_empty() {
        bail!("No frames decoded from {}", video.display());
    }
    Ok(frames)
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn run_bench_live(args: BenchLiveArgs) -> Result<()> {
    let live_fast = match args.mode.as_str() {
        "live" => true,
        "export" => false,
        other => bail!("--mode must be 'live' or 'export', not '{other}'"),
    };
    let (cfg, prof_name) = configure_profile(AppConfig::load(), &args.profile);
    let video = resolve(&cfg.repo_root, &args.video);
    let source = resolve(&cfg.repo_root, &args.source);

    let needed = args.warmup + args.frames;
    let decoded = decode_frames(&cfg, &video, needed)?;
    let (w, h) = (decoded[0].width, decoded[0].height);
    println!(
        "Decoded {} frames ({w}x{h}) from {}",
        decoded.len(),
        video.display()
    );

    let mut engine = SwapEngine::from_config(cfg.clone())?;
    let src = load_image_bgr(&source)?;
    let src_res = engine.analyze_source(&src.data, src.width as u32, src.height as u32)?;
    if src_res.faces.is_empty() {
        bail!("No face found in source {}", source.display());
    }

    let mut params = SwapParams::default();
    params.restoration_enabled = args.restore;
    engine.prepare_for_pipeline(&params);
    engine.reset_temporal();

    let ctx = FrameProcessContext {
        source_id: Some(src_res.source_id.as_str()),
        source_face_index: 0,
        params: &params,
        face_mappings: &[],
        use_temporal: true,
        live_fast,
    };

    // Loop the decoded clip if it is shorter than warm-up + timed frames.
    let mut times = Vec::with_capacity(args.frames);
    let mut stage_sum = StageTimings::default();
    let mut swapped_frames = 0usize;
    let mut first_frame_ms = 0.0;
    let mut peak_vram = 0.0f32;
    for i in 0..needed {
        let mut frame = decoded[i % decoded.len()].clone();
        let t0 = Instant::now();
        let st = engine.process_frame(&mut frame, &ctx)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            first_frame_ms = ms;
        }
        peak_vram = peak_vram.max(st.vram_used_mb);
        if i < args.warmup {
            continue;
        }
        times.push(ms);
        if st.faces_swapped > 0 {
            swapped_frames += 1;
        }
        let s = st.stages;
        stage_sum.detect_ms += s.detect_ms;
        stage_sum.assign_ms += s.assign_ms;
        stage_sum.landmarks_ms += s.landmarks_ms;
        stage_sum.parse_ms += s.parse_ms;
        stage_sum.swap_ms += s.swap_ms;
        stage_sum.composite_ms += s.composite_ms;
        stage_sum.hair_ms += s.hair_ms;
        stage_sum.post_ms += s.post_ms;
    }

    let n = times.len().max(1) as f64;
    let total: f64 = times.iter().sum();
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = total / n;
    let div = |v: f64| (v / n * 100.0).round() / 100.0;
    let stage_means = StageTimings {
        detect_ms: div(stage_sum.detect_ms),
        assign_ms: div(stage_sum.assign_ms),
        landmarks_ms: div(stage_sum.landmarks_ms),
        parse_ms: div(stage_sum.parse_ms),
        swap_ms: div(stage_sum.swap_ms),
        composite_ms: div(stage_sum.composite_ms),
        hair_ms: div(stage_sum.hair_ms),
        post_ms: div(stage_sum.post_ms),
    };

    let report = BenchLiveReport {
        platform: swapface_platform::platform_tag(),
        execution_provider: engine.vram_manager().primary_execution_provider(),
        profile: prof_name.as_str().to_string(),
        mode: args.mode.clone(),
        restore: args.restore,
        video: video.display().to_string(),
        width: w,
        height: h,
        frames_timed: times.len(),
        warmup_frames: args.warmup,
        fps: if total > 0.0 { 1000.0 * n / total } else { 0.0 },
        ms_mean: mean,
        ms_p50: percentile(&sorted, 0.50),
        ms_p95: percentile(&sorted, 0.95),
        ms_max: sorted.last().copied().unwrap_or(0.0),
        first_frame_ms,
        faces_swapped_frames: swapped_frames,
        stage_means_ms: stage_means,
        peak_vram_mb: peak_vram.max(get_vram_used_mb(0)),
    };
    engine.vram_manager().unload_all();

    println!(
        "{} | EP {} | profile {} | mode {}{}",
        report.platform,
        report.execution_provider,
        report.profile,
        report.mode,
        if report.restore { " + restorer" } else { "" }
    );
    println!(
        "{:.2} FPS | mean {:.1} ms | p50 {:.1} | p95 {:.1} | max {:.1} | first frame {:.0} ms | swapped {}/{} | peak VRAM {:.0} MiB",
        report.fps,
        report.ms_mean,
        report.ms_p50,
        report.ms_p95,
        report.ms_max,
        report.first_frame_ms,
        report.faces_swapped_frames,
        report.frames_timed,
        report.peak_vram_mb
    );
    let s = &report.stage_means_ms;
    println!(
        "stages (mean ms): detect {:.1} | assign {:.1} | landmarks {:.1} | parse {:.1} | swap {:.1} | composite {:.1} | hair {:.1} | post {:.1}",
        s.detect_ms, s.assign_ms, s.landmarks_ms, s.parse_ms, s.swap_ms, s.composite_ms, s.hair_ms, s.post_ms
    );

    if let Some(path) = args.json {
        let path = resolve(&cfg.repo_root, &path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
        println!("Wrote {}", path.display());
    }
    Ok(())
}
