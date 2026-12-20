use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;

mod bench_live;
use bench_live::{run_bench_live, BenchLiveArgs};

use swapface_core::{
    get_vram_used_mb, write_atomic, AppConfig, GalleryStore, ProfileConfig, ProfileName,
    SwapEngine, SwapParams, TelemetryService, VideoSwapOptions, HARD_VRAM_CAP_MB,
};
use swapface_video::{
    collect_hardware_capabilities, crossbeam_channel, list_cameras, load_image_bgr,
    probe_video_info, start_video_job, swap_single_image, ImageSwapRequest, JobEvent,
    VideoSwapRequest,
};

#[derive(Parser)]
#[command(name = "swapface-cli", version, about = "Open Swapface pure-Rust CLI & benchmark runner")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect CPU, RAM, GPU, VRAM, ONNX Runtime EPs, FFmpeg, NVENC/NVDEC, and virtual cameras
    CheckHw {
        /// Execution profile (eco | balanced | turbo)
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
    /// Swap a face in a single still image
    SwapImage {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        target: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "balanced")]
        profile: String,
        #[arg(long)]
        no_restore: bool,
    },
    /// Swap a face across a video (.mp4 / .ts / .m2ts / .mts / .mov / .mkv)
    SwapVideo {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        target: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "balanced")]
        profile: String,
        #[arg(long)]
        no_restore: bool,
        #[arg(long)]
        trim_start: Option<f64>,
        #[arg(long)]
        trim_end: Option<f64>,
        #[arg(long)]
        upscale_2x: bool,
        #[arg(long)]
        fps_limit: Option<f64>,
        #[arg(long)]
        no_audio: bool,
        #[arg(long)]
        auto_rotate: bool,
    },
    /// Run canonical 4-case benchmark matrix and compare against Python baseline JSON
    Bench {
        #[arg(long, default_value = "benchmarks/python_baseline.json")]
        compare: PathBuf,
        #[arg(long, default_value = "benchmarks/rust_comparison.json")]
        output: PathBuf,
        #[arg(long, default_value = "balanced")]
        profile: String,
    },
    /// Measure per-frame swap latency the way the Live tab / Player run it (no encode, frames
    /// pre-decoded into memory so only the engine is timed)
    BenchLive {
        /// Video to pull frames from
        #[arg(long, default_value = "benchmarks/fixtures/bench_720p.mp4")]
        video: PathBuf,
        /// Source face image
        #[arg(long, default_value = "benchmarks/fixtures/src_portrait.png")]
        source: PathBuf,
        /// `live` = Live tab / Player settings (fast path); `export` = video-export settings
        #[arg(long, default_value = "live")]
        mode: String,
        /// Frames to time (after warm-up)
        #[arg(long, default_value_t = 120)]
        frames: usize,
        /// Untimed warm-up frames (model loading, cuDNN/TensorRT tuning)
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        /// Turn the face restorer on
        #[arg(long)]
        restore: bool,
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Also write the results as JSON here
        #[arg(long)]
        json: Option<PathBuf>,
    },
}

fn configure_profile(mut cfg: AppConfig, profile_str: &str) -> (AppConfig, ProfileName) {
    let prof = ProfileName::from_str_lossy(profile_str);
    cfg.default_profile = prof;
    (cfg, prof)
}

fn run_check_hw(profile_str: &str, as_json: bool) -> Result<()> {
    let (cfg, prof_name) = configure_profile(AppConfig::load(), profile_str);
    let profile_cfg = ProfileConfig::for_profile(prof_name);
    let telemetry = TelemetryService::new(&cfg);
    let caps = collect_hardware_capabilities(&cfg);
    let report = telemetry.hardware_report(&profile_cfg, caps);
    let cameras = list_cameras();

    if as_json {
        #[derive(Serialize)]
        struct FullHw<'a> {
            #[serde(flatten)]
            report: &'a swapface_core::HardwareReport,
            cameras: &'a [swapface_video::CameraInfoSummary],
        }
        let payload = FullHw {
            report: &report,
            cameras: &cameras,
        };
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "CPU: {} ({} cores / {} threads, {:.1}% usage)",
            report.cpu.name,
            report.cpu.physical_cores,
            report.cpu.logical_processors,
            report.cpu.usage_pct
        );
        println!(
            "RAM: {:.1} MiB total / {:.1} MiB available ({:.1}% used)",
            report.ram.total_mb, report.ram.available_mb, report.ram.used_pct
        );
        if let Some(gpu) = &report.gpu {
            println!(
                "GPU: {} (driver {:?}, CC {:?}) | VRAM: {:.1}/{:.1} MiB (budget {} MiB)",
                gpu.name,
                gpu.driver_version,
                gpu.compute_capability,
                gpu.vram_used_mb,
                gpu.vram_total_mb,
                gpu.vram_budget_mb
            );
        } else {
            println!("GPU: Not detected via NVML");
        }
        println!(
            "Platform: {} | ORT EPs: CUDA={} TensorRT={} DirectML={} CoreML={}",
            swapface_platform::platform_tag(),
            report.capabilities.cuda_ep,
            report.capabilities.tensorrt_ep,
            report.capabilities.directml_ep,
            report.capabilities.coreml_ep
        );
        println!(
            "FFmpeg: {} | FFprobe: {} | NVENC={} NVDEC={}",
            report.capabilities.ffmpeg_path.as_deref().unwrap_or("<missing>"),
            report.capabilities.ffprobe_path.as_deref().unwrap_or("<missing>"),
            report.capabilities.nvenc_h264,
            report.capabilities.nvdec_h264
        );
        println!(
            "Virtual cameras (registry probe): {:?}",
            report.capabilities.virtual_cam_backends
        );
        println!("Attached webcams (nokhwa): {} found", cameras.len());
        for c in cameras {
            println!("  [{}] {}", c.index, c.name);
        }
    }
    Ok(())
}

fn run_swap_image(
    source: PathBuf,
    target: PathBuf,
    output: PathBuf,
    profile_str: &str,
    no_restore: bool,
) -> Result<()> {
    let (cfg, _) = configure_profile(AppConfig::load(), profile_str);
    let gallery = GalleryStore::new(&cfg.outputs_dir, 200);
    let mut engine = SwapEngine::from_config(cfg)?;

    let src_bgr = load_image_bgr(&source)?;
    let src_res = engine.analyze_source(&src_bgr.data, src_bgr.width as u32, src_bgr.height as u32)?;
    if src_res.faces.is_empty() {
        anyhow::bail!("No face detected in source image {}", source.display());
    }

    let mut params = SwapParams::default();
    if no_restore {
        params.restoration_enabled = false;
    }

    let res = swap_single_image(
        &mut engine,
        ImageSwapRequest {
            target_path: target,
            output_path: Some(output),
            source_id: Some(src_res.source_id),
            source_face_index: 0,
            swap_params: params,
            face_mappings: Vec::new(),
            source_label: source.file_name().map(|s| s.to_string_lossy().into_owned()),
        },
        Some(&gallery),
    )?;

    println!(
        "Image swap complete: {}x{}, detected={}, swapped={}, elapsed={:.1} ms -> {}",
        res.width,
        res.height,
        res.faces_detected,
        res.faces_swapped,
        res.elapsed_ms,
        res.output_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_swap_video(
    source: PathBuf,
    target: PathBuf,
    output: PathBuf,
    profile_str: &str,
    no_restore: bool,
    trim_start: Option<f64>,
    trim_end: Option<f64>,
    upscale_2x: bool,
    fps_limit: Option<f64>,
    no_audio: bool,
    auto_rotate: bool,
) -> Result<()> {
    let (cfg, _) = configure_profile(AppConfig::load(), profile_str);
    let gallery = Arc::new(GalleryStore::new(&cfg.outputs_dir, 200));
    let mut engine = SwapEngine::from_config(cfg)?;

    let src_bgr = load_image_bgr(&source)?;
    let src_res = engine.analyze_source(&src_bgr.data, src_bgr.width as u32, src_bgr.height as u32)?;
    if src_res.faces.is_empty() {
        anyhow::bail!("No face detected in source image {}", source.display());
    }

    let mut params = SwapParams::default();
    if no_restore {
        params.restoration_enabled = false;
    }
    let profile_cfg = engine.vram_manager().profile();
    let v_opts = VideoSwapOptions {
        preset: profile_cfg.nvenc_preset.to_string(),
        cq_or_crf: profile_cfg.nvenc_cq,
        keep_audio: !no_audio,
        fps_limit,
        trim_start_s: trim_start,
        trim_end_s: trim_end,
        upscale_2x,
        auto_rotate,
        live_preview: false,
        ..VideoSwapOptions::default()
    };

    let engine_arc = Arc::new(Mutex::new(engine));
    let (tx, rx) = crossbeam_channel::unbounded();
    let mut handle = start_video_job(
        engine_arc,
        Some(gallery),
        VideoSwapRequest {
            input_path: target,
            output_path: output,
            source_id: Some(src_res.source_id),
            source_face_index: 0,
            swap_params: params,
            face_mappings: Vec::new(),
            video_options: v_opts,
            source_label: source.file_name().map(|s| s.to_string_lossy().into_owned()),
        },
        tx,
    )?;

    let mut last_printed_pct = -10.0f32;
    while let Ok(ev) = rx.recv() {
        match ev {
            JobEvent::Queued => println!("[0.0%] Queued"),
            JobEvent::Processing {
                progress_pct,
                processed_frames,
                total_frames,
                fps,
                ..
            } => {
                if progress_pct - last_printed_pct >= 10.0 || processed_frames == total_frames {
                    last_printed_pct = progress_pct;
                    println!(
                        "[{progress_pct:.1}%] Frame {processed_frames}/{total_frames} ({fps:.2} fps)"
                    );
                }
            }
            JobEvent::Finalizing {
                progress_pct,
                message,
            } => {
                println!("[{progress_pct:.1}%] {message}");
            }
            JobEvent::Completed {
                progress_pct,
                output_path,
                stats,
            } => {
                println!(
                    "[{progress_pct:.1}%] Completed -> {} | steady_fps={:.2} mean_frame={:.1}ms wall={:.1}ms vram={:.1}MiB frames={} dur={:.3}s audio={}",
                    output_path.display(),
                    stats.steady_fps,
                    stats.mean_frame_ms,
                    stats.wall_ms,
                    stats.peak_vram_mb,
                    stats.output_frames,
                    stats.output_duration_s,
                    stats.has_audio
                );
            }
            JobEvent::Failed { error } => {
                eprintln!("Job failed: {error}");
            }
            JobEvent::Cancelled => {
                eprintln!("Job cancelled");
            }
        }
    }

    let _ = handle.wait()?;
    Ok(())
}

#[derive(Debug, Serialize)]
struct BaselineComparison {
    python_steady_fps: f64,
    python_mean_frame_ms: f64,
    python_wall_ms: f64,
    python_peak_vram_mb: f64,
    steady_fps_speedup: f64,
    mean_frame_ms_speedup: f64,
    wall_ms_speedup: f64,
    beats_python_steady_fps: bool,
    beats_python_mean_frame_ms: bool,
    beats_python_wall_ms: bool,
}

#[derive(Debug, Serialize)]
struct RustBenchRun {
    case: String,
    mode: String,
    landmarker: String,
    input_file: String,
    profile: String,
    restoration_enabled: bool,
    cold_load_ms: f64,
    analyze_source_ms: f64,
    first_frame_process_ms: f64,
    wall_ms: f64,
    steady_fps: f64,
    mean_frame_ms: f64,
    p95_frame_ms: f64,
    process_only_mean_ms: f64,
    baseline_vram_mb: f32,
    peak_vram_mb: f32,
    decoded_frames: u64,
    output_frames: u64,
    output_duration_s: f64,
    has_audio: bool,
    encoder_used: String,
    hw_decode_used: bool,
    max_running_progress_pct: f32,
    final_progress_pct: f32,
    finalizing_gap_ms: f64,
    comparison: Option<BaselineComparison>,
}

#[derive(Debug, Serialize)]
struct RustComparisonReport {
    schema_version: u32,
    generated_at_utc: String,
    gpu: Option<swapface_core::GpuTelemetry>,
    profile: String,
    steady_frame_window: String,
    canonical_model_set: Vec<String>,
    compare_baseline_path: String,
    runs: Vec<RustBenchRun>,
    summary: BenchSummary,
}

#[derive(Debug, Serialize)]
struct BenchSummary {
    all_runs_beat_python_steady_fps: bool,
    all_runs_beat_python_mean_frame_ms: bool,
    all_runs_beat_python_wall_ms: bool,
    all_runs_within_vram_budget: bool,
    all_runs_output_valid: bool,
    max_peak_vram_mb: f32,
    vram_budget_mb: u32,
}

fn utc_now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn run_bench(compare_path: PathBuf, output_path: PathBuf, profile_str: &str) -> Result<()> {
    let (cfg, prof_name) = configure_profile(AppConfig::load(), profile_str);
    let profile_cfg = ProfileConfig::for_profile(prof_name);
    let repo_root = cfg.repo_root.clone();

    let resolve_repo_rel = |p: &Path| -> PathBuf {
        if p.is_absolute() || p.exists() {
            p.to_path_buf()
        } else {
            repo_root.join(p)
        }
    };

    let compare_abs = resolve_repo_rel(&compare_path);
    let output_abs = if output_path.is_absolute() {
        output_path
    } else if compare_path.exists() {
        output_path
    } else {
        repo_root.join(output_path)
    };

    let baseline_json: Option<serde_json::Value> = if compare_abs.is_file() {
        let raw = fs::read_to_string(&compare_abs)
            .with_context(|| format!("Failed to read baseline {}", compare_abs.display()))?;
        Some(serde_json::from_str(&raw)?)
    } else {
        None
    };

    let fixtures_dir = repo_root.join("benchmarks").join("fixtures");
    let src_portrait_path = fixtures_dir.join("src_portrait.png");
    let src_bgr = load_image_bgr(&src_portrait_path)?;

    let tmp_dir = repo_root.join("target").join("bench_tmp");
    fs::create_dir_all(&tmp_dir)?;

    let matrix = [
        ("bench_720p_mp4", "default_hyperreal", "bench_720p.mp4", true),
        ("bench_720p_mp4", "fast", "bench_720p.mp4", false),
        ("bench_720p_offset_ts", "default_hyperreal", "bench_720p_offset.ts", true),
        ("bench_720p_offset_ts", "fast", "bench_720p_offset.ts", false),
    ];

    let mut runs = Vec::with_capacity(matrix.len());
    let ffprobe = cfg
        .find_ffprobe()
        .context("ffprobe not found for benchmark output verification")?;

    for (case_name, mode_name, input_file, restore) in matrix {
        let input_path = fixtures_dir.join(input_file);
        let out_ext = input_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("mp4");
        let bench_out = tmp_dir.join(format!("{case_name}_{mode_name}.{out_ext}"));
        let _ = fs::remove_file(&bench_out);

        let baseline_vram_mb = get_vram_used_mb(0);
        let mut engine = SwapEngine::from_config(cfg.clone())?;

        let t_src = Instant::now();
        let src_res = engine.analyze_source(
            &src_bgr.data,
            src_bgr.width as u32,
            src_bgr.height as u32,
        )?;
        let analyze_source_ms = t_src.elapsed().as_secs_f64() * 1000.0;
        if src_res.faces.is_empty() {
            anyhow::bail!("No face detected in {}", src_portrait_path.display());
        }

        let mut params = SwapParams::default();
        params.restoration_enabled = restore;

        let v_opts = VideoSwapOptions {
            preset: profile_cfg.nvenc_preset.to_string(),
            cq_or_crf: profile_cfg.nvenc_cq,
            keep_audio: true,
            live_preview: false,
            ..VideoSwapOptions::default()
        };

        let engine_arc = Arc::new(Mutex::new(engine));
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut handle = start_video_job(
            engine_arc.clone(),
            None,
            VideoSwapRequest {
                input_path: input_path.clone(),
                output_path: bench_out.clone(),
                source_id: Some(src_res.source_id),
                source_face_index: 0,
                swap_params: params,
                face_mappings: Vec::new(),
                video_options: v_opts,
                source_label: Some("src_portrait.png".to_string()),
            },
            tx,
        )?;

        while rx.recv().is_ok() {}
        let stats = handle.wait()?;
        let _verified_out = probe_video_info(&ffprobe, &bench_out)?;
        let _ = fs::remove_file(&bench_out);

        // Drop engine sessions cleanly between benchmark cases so each run starts cold.
        if let Ok(eng) = engine_arc.lock() {
            eng.vram_manager().unload_all();
        }
        drop(engine_arc);

        let cold_load_ms = analyze_source_ms + stats.first_frame_process_ms;

        let comparison = baseline_json.as_ref().and_then(|bj| {
            let py_runs = bj.get("runs")?.as_array()?;
            let py_run = py_runs.iter().find(|r| {
                r.get("case").and_then(|v| v.as_str()) == Some(case_name)
                    && r.get("mode").and_then(|v| v.as_str()) == Some(mode_name)
            })?;
            let py_fps = py_run.get("steady_fps")?.as_f64()?;
            let py_mean = py_run.get("mean_frame_ms")?.as_f64()?;
            let py_wall = py_run.get("wall_ms")?.as_f64()?;
            let py_vram = py_run.get("peak_vram_mb")?.as_f64().unwrap_or(0.0);

            Some(BaselineComparison {
                python_steady_fps: round3(py_fps),
                python_mean_frame_ms: round2(py_mean),
                python_wall_ms: round2(py_wall),
                python_peak_vram_mb: round2(py_vram),
                steady_fps_speedup: round2(stats.steady_fps / py_fps.max(1e-6)),
                mean_frame_ms_speedup: round2(py_mean / stats.mean_frame_ms.max(1e-6)),
                wall_ms_speedup: round2(py_wall / stats.wall_ms.max(1e-6)),
                beats_python_steady_fps: stats.steady_fps > py_fps,
                beats_python_mean_frame_ms: stats.mean_frame_ms < py_mean,
                beats_python_wall_ms: stats.wall_ms < py_wall,
            })
        });

        println!(
            "[{case_name} | {mode_name}] steady_fps={:.2} (vs py {:.2}), mean={:.1}ms, wall={:.1}ms, peak_vram={:.1} MiB, frames={}, dur={:.3}s, audio={}",
            stats.steady_fps,
            comparison.as_ref().map(|c| c.python_steady_fps).unwrap_or(0.0),
            stats.mean_frame_ms,
            stats.wall_ms,
            stats.peak_vram_mb,
            stats.output_frames,
            stats.output_duration_s,
            stats.has_audio
        );

        runs.push(RustBenchRun {
            case: case_name.to_string(),
            mode: mode_name.to_string(),
            landmarker: "fan_68_5".to_string(),
            input_file: input_file.to_string(),
            profile: prof_name.as_str().to_string(),
            restoration_enabled: restore,
            cold_load_ms: round2(cold_load_ms),
            analyze_source_ms: round2(analyze_source_ms),
            first_frame_process_ms: round2(stats.first_frame_process_ms),
            wall_ms: round2(stats.wall_ms),
            steady_fps: round3(stats.steady_fps),
            mean_frame_ms: round2(stats.mean_frame_ms),
            p95_frame_ms: round2(stats.p95_frame_ms),
            process_only_mean_ms: round2(stats.process_only_mean_ms),
            baseline_vram_mb,
            peak_vram_mb: stats.peak_vram_mb,
            decoded_frames: stats.decoded_frames,
            output_frames: stats.output_frames,
            output_duration_s: round3(stats.output_duration_s),
            has_audio: stats.has_audio,
            encoder_used: stats.encoder_used,
            hw_decode_used: stats.hw_decode_used,
            max_running_progress_pct: stats.max_running_progress_pct,
            final_progress_pct: stats.final_progress_pct,
            finalizing_gap_ms: round2(stats.finalizing_gap_ms),
            comparison,
        });
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    let vram_budget_mb = profile_cfg.vram_cap_mb.min(HARD_VRAM_CAP_MB);
    let max_peak_vram_mb = runs
        .iter()
        .map(|r| r.peak_vram_mb)
        .fold(0.0f32, f32::max);
    let all_runs_beat_python_steady_fps = runs
        .iter()
        .all(|r| r.comparison.as_ref().map(|c| c.beats_python_steady_fps).unwrap_or(true));
    let all_runs_beat_python_mean_frame_ms = runs
        .iter()
        .all(|r| r.comparison.as_ref().map(|c| c.beats_python_mean_frame_ms).unwrap_or(true));
    let all_runs_beat_python_wall_ms = runs
        .iter()
        .all(|r| r.comparison.as_ref().map(|c| c.beats_python_wall_ms).unwrap_or(true));
    let all_runs_within_vram_budget = runs
        .iter()
        .all(|r| r.peak_vram_mb <= HARD_VRAM_CAP_MB as f32);
    let all_runs_output_valid = runs.iter().all(|r| {
        r.output_frames == 120
            && (r.output_duration_s - 4.0).abs() <= 0.1
            && r.has_audio
            && r.final_progress_pct == 100.0
    });

    let telemetry = TelemetryService::new(&cfg);
    let gpu = telemetry.collect_gpu_telemetry(vram_budget_mb);

    let report = RustComparisonReport {
        schema_version: 1,
        generated_at_utc: utc_now_iso(),
        gpu,
        profile: prof_name.as_str().to_string(),
        steady_frame_window: "frames[10..120]".to_string(),
        canonical_model_set: vec![
            "scrfd_2.5g.fp16".to_string(),
            "hyperswap_1a_256".to_string(),
            "bisenet_resnet_34.fp16".to_string(),
            "xseg_3.fp16".to_string(),
            "fan_68_5".to_string(),
            "gfpgan_1.4 (default_hyperreal only)".to_string(),
        ],
        compare_baseline_path: compare_abs.to_string_lossy().into_owned(),
        runs,
        summary: BenchSummary {
            all_runs_beat_python_steady_fps,
            all_runs_beat_python_mean_frame_ms,
            all_runs_beat_python_wall_ms,
            all_runs_within_vram_budget,
            all_runs_output_valid,
            max_peak_vram_mb,
            vram_budget_mb,
        },
    };

    let json_bytes = serde_json::to_vec_pretty(&report)?;
    write_atomic(&output_abs, &json_bytes)?;
    println!("Wrote benchmark comparison to {}", output_abs.display());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::CheckHw { profile, json } => run_check_hw(&profile, json),
        Commands::SwapImage {
            source,
            target,
            output,
            profile,
            no_restore,
        } => run_swap_image(source, target, output, &profile, no_restore),
        Commands::SwapVideo {
            source,
            target,
            output,
            profile,
            no_restore,
            trim_start,
            trim_end,
            upscale_2x,
            fps_limit,
            no_audio,
            auto_rotate,
        } => run_swap_video(
            source,
            target,
            output,
            &profile,
            no_restore,
            trim_start,
            trim_end,
            upscale_2x,
            fps_limit,
            no_audio,
            auto_rotate,
        ),
        Commands::Bench {
            compare,
            output,
            profile,
        } => run_bench(compare, output, &profile),
        Commands::BenchLive {
            video,
            source,
            mode,
            frames,
            warmup,
            restore,
            profile,
            json,
        } => run_bench_live(BenchLiveArgs {
            video,
            source,
            mode,
            frames,
            warmup,
            restore,
            profile,
            json,
        }),
    }
}
