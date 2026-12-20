use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

use image::{Delay, Frame as AnimFrame, RgbaImage};
use swapface_core::{
    AppConfig, GalleryStore, ProfileConfig, ProfileName, SwapEngine, SwapParams, VideoSwapOptions,
    HARD_VRAM_CAP_MB,
};
use swapface_video::{
    convert_gif_webp_to_mp4, crossbeam_channel, list_cameras, load_image_bgr,
    probe_hardware_ffmpeg, probe_video_info, probe_virtual_cameras, should_apply_aac_adtstoasc,
    stage_temp_path_in_output_dir, start_video_job, swap_single_image, ImageSwapRequest, JobEvent,
    VideoSwapRequest,
};

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(name: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("oswf_video_test_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn verify_no_blank_sampled_frames(ffmpeg: &Path, video_path: &Path, width: u32, height: u32) {
    let mut out = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(video_path)
        .args([
            "-vf",
            "select='eq(n\\,0)+eq(n\\,30)+eq(n\\,60)+eq(n\\,90)+eq(n\\,119)'",
            "-fps_mode",
            "vfr",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run ffmpeg frame sampler");
    assert!(
        out.status.success(),
        "ffmpeg frame sampler failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let raw = std::mem::take(&mut out.stdout);
    assert!(
        raw.len() >= frame_bytes * 4,
        "Expected >= 4 sampled frames ({} bytes), got {} bytes",
        frame_bytes * 4,
        raw.len()
    );

    let sampled_count = raw.len() / frame_bytes;
    let mut means = Vec::new();
    for i in 0..sampled_count {
        let frame = &raw[i * frame_bytes..(i + 1) * frame_bytes];
        let sum: u64 = frame.iter().map(|&b| b as u64).sum();
        let mean = sum as f64 / frame.len() as f64;
        let var: f64 = frame
            .iter()
            .step_by(17)
            .map(|&b| {
                let d = b as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (frame.len() / 17).max(1) as f64;
        assert!(
            mean > 5.0 && mean < 250.0,
            "Sampled frame {i} looks blank/saturated (mean={mean:.2})"
        );
        assert!(
            var > 25.0,
            "Sampled frame {i} looks uniform/corrupted (var={var:.2})"
        );
        means.push(mean);
    }
    assert!(sampled_count >= 5, "Expected 5 sampled frames, got {sampled_count}");
}

#[test]
fn test_probe_mp4_ts_and_hardware() {
    let cfg = AppConfig::load();
    let ffmpeg = cfg.find_ffmpeg().expect("ffmpeg available");
    let ffprobe = cfg.find_ffprobe().expect("ffprobe available");

    let mp4_path = cfg.repo_root.join("benchmarks/fixtures/bench_720p.mp4");
    let mp4_info = probe_video_info(&ffprobe, &mp4_path).expect("probe mp4");
    assert_eq!(mp4_info.width, 1280);
    assert_eq!(mp4_info.height, 720);
    assert!((mp4_info.fps - 30.0).abs() < 0.1);
    assert_eq!(mp4_info.total_frames, 120);
    assert!((mp4_info.duration_s - 4.0).abs() <= 0.05);
    assert!(mp4_info.has_audio);
    assert_eq!(mp4_info.audio_codec.as_deref(), Some("aac"));
    assert!(!mp4_info.is_interlaced);

    let ts_path = cfg.repo_root.join("benchmarks/fixtures/bench_720p_offset.ts");
    let ts_info = probe_video_info(&ffprobe, &ts_path).expect("probe ts");
    assert_eq!(ts_info.width, 1280);
    assert_eq!(ts_info.height, 720);
    assert!((ts_info.fps - 30.0).abs() < 0.1);
    assert_eq!(ts_info.total_frames, 120);
    assert!((ts_info.duration_s - 4.0).abs() <= 0.1);
    assert!(ts_info.has_audio);
    assert_eq!(ts_info.audio_codec.as_deref(), Some("aac"));
    assert!(ts_info.start_time_s > 10.0);

    let (nvenc_ok, nvdec_ok) = probe_hardware_ffmpeg(&ffmpeg, &ffprobe);
    assert!(nvenc_ok, "Expected h264_nvenc preflight on RTX 3050");
    assert!(nvdec_ok, "Expected h264_cuvid available");

    // Read-only registry probe and 0-webcam-safe enumeration must never panic.
    let _vcams = probe_virtual_cameras();
    let _cams = list_cameras();
}

#[test]
fn test_mux_bsf_and_staging_rules() {
    let ts_in = Path::new("clip.ts");
    let mp4_in = Path::new("clip.mp4");
    let mp4_out = Path::new("out.mp4");
    let mov_out = Path::new("out.mov");
    let ts_out = Path::new("out.ts");

    assert!(should_apply_aac_adtstoasc(true, ts_in, Some("aac"), mp4_out));
    assert!(should_apply_aac_adtstoasc(true, ts_in, Some("AAC"), mov_out));
    assert!(!should_apply_aac_adtstoasc(false, ts_in, Some("aac"), mp4_out));
    assert!(!should_apply_aac_adtstoasc(true, ts_in, Some("mp2"), mp4_out));
    assert!(!should_apply_aac_adtstoasc(true, mp4_in, Some("aac"), mp4_out));
    assert!(!should_apply_aac_adtstoasc(true, ts_in, Some("aac"), ts_out));

    let tmp_dir = TempTestDir::new("stage");
    let out_file = tmp_dir.path().join("final_video.mp4");
    let staged = stage_temp_path_in_output_dir(&out_file, "vid", "mp4").expect("stage path");
    assert_eq!(staged.parent(), out_file.parent());
}

#[test]
fn test_e2e_mp4_and_ts_swaps() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut cfg = AppConfig::load();
    cfg.default_profile = ProfileName::Balanced;
    let ffmpeg = cfg.find_ffmpeg().expect("ffmpeg available");
    let ffprobe = cfg.find_ffprobe().expect("ffprobe available");

    let tmp_dir = TempTestDir::new("e2e_mp4_ts");
    let gallery = Arc::new(GalleryStore::new(tmp_dir.path(), 50));

    let baseline_nvml = swapface_core::get_vram_used_mb(0);
    let mut engine = SwapEngine::from_config(cfg.clone()).expect("init SwapEngine");
    let src_path = cfg.repo_root.join("benchmarks/fixtures/src_portrait.png");
    let src_bgr = load_image_bgr(&src_path).expect("load source portrait");
    let src_res = engine
        .analyze_source(&src_bgr.data, src_bgr.width as u32, src_bgr.height as u32)
        .expect("analyze source");
    assert!(!src_res.faces.is_empty());

    let engine_arc = Arc::new(Mutex::new(engine));
    let prof = ProfileConfig::for_profile(ProfileName::Balanced);

    let cases = [
        ("bench_720p.mp4", "out_from_mp4.mp4", true),
        ("bench_720p_offset.ts", "out_from_ts.mp4", false),
        ("bench_720p_offset.ts", "out_from_ts.ts", false),
    ];

    for (in_name, out_name, restore) in cases {
        let in_path = cfg.repo_root.join("benchmarks/fixtures").join(in_name);
        let out_path = tmp_dir.path().join(out_name);

        let mut params = SwapParams::default();
        params.restoration_enabled = restore;

        let v_opts = VideoSwapOptions {
            preset: prof.nvenc_preset.to_string(),
            cq_or_crf: prof.nvenc_cq,
            keep_audio: true,
            live_preview: true,
            ..VideoSwapOptions::default()
        };

        let (tx, rx) = crossbeam_channel::unbounded();
        let mut handle = start_video_job(
            Arc::clone(&engine_arc),
            Some(Arc::clone(&gallery)),
            VideoSwapRequest {
                input_path: in_path,
                output_path: out_path.clone(),
                source_id: Some(src_res.source_id.clone()),
                source_face_index: 0,
                swap_params: params,
                face_mappings: Vec::new(),
                video_options: v_opts,
                source_label: Some("src_portrait.png".to_string()),
            },
            tx,
        )
        .expect("start_video_job");

        let mut saw_finalizing = false;
        let mut saw_completed = false;
        let mut max_running_pct = 0.0f32;
        while let Ok(ev) = rx.recv() {
            match ev {
                JobEvent::Processing { progress_pct, .. } => {
                    assert!(
                        progress_pct <= 99.0,
                        "Running progress must cap at 99.0%, got {progress_pct}"
                    );
                    assert!(
                        (progress_pct - 99.9).abs() > 0.01,
                        "Must never stall/emit 99.9%"
                    );
                    max_running_pct = max_running_pct.max(progress_pct);
                }
                JobEvent::Finalizing { progress_pct, .. } => {
                    assert!((progress_pct - 99.5).abs() < 0.01);
                    saw_finalizing = true;
                }
                JobEvent::Completed {
                    progress_pct,
                    output_path,
                    stats,
                } => {
                    assert!((progress_pct - 100.0).abs() < 0.01);
                    assert_eq!(output_path, out_path);
                    let delta_nvml = (stats.peak_vram_mb - baseline_nvml).max(0.0);
                    let model_vram = engine_arc.lock().unwrap().vram_manager().tracked_model_vram_mb();
                    assert!(
                        delta_nvml <= HARD_VRAM_CAP_MB as f32,
                        "{out_name}: VRAM delta ({delta_nvml:.1} MiB; total={:.1}, baseline={baseline_nvml:.1}) exceeded {HARD_VRAM_CAP_MB} MiB cap",
                        stats.peak_vram_mb
                    );
                    assert!(
                        model_vram <= HARD_VRAM_CAP_MB as f32,
                        "{out_name}: model VRAM ({model_vram:.1} MiB) exceeded {HARD_VRAM_CAP_MB} MiB cap"
                    );
                    saw_completed = true;
                }
                JobEvent::Failed { error } => panic!("Unexpected job failure: {error}"),
                _ => {}
            }
        }

        let stats = handle.wait().expect("job wait ok");
        assert!(saw_finalizing, "Missing Finalizing(99.5%) event for {out_name}");
        assert!(saw_completed, "Missing Completed(100.0%) event for {out_name}");
        assert!(max_running_pct > 90.0);
        assert!(out_path.is_file());
        assert!(fs::metadata(&out_path).unwrap().len() > 10_000);

        let probed = probe_video_info(&ffprobe, &out_path).expect("probe output");
        assert_eq!(probed.width, 1280);
        assert_eq!(probed.height, 720);
        assert!(
            (probed.total_frames as i64 - 120).abs() <= 1,
            "{out_name}: expected ~120 frames, got {}",
            probed.total_frames
        );
        assert!(
            (probed.duration_s - 4.0).abs() <= 0.1,
            "{out_name}: expected ~4.0s duration, got {}",
            probed.duration_s
        );
        assert!(probed.has_audio, "{out_name}: expected audio preserved");
        assert_eq!(stats.faces_swapped_total, 120);

        verify_no_blank_sampled_frames(&ffmpeg, &out_path, 1280, 720);
    }

    assert_eq!(gallery.list_items().len(), 3);
    engine_arc.lock().unwrap().vram_manager().unload_all();
}

#[test]
fn test_e2e_trim_and_upscale_2x() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut cfg = AppConfig::load();
    cfg.default_profile = ProfileName::Balanced;
    let ffprobe = cfg.find_ffprobe().expect("ffprobe available");

    let tmp_dir = TempTestDir::new("e2e_trim_2x");
    let mut engine = SwapEngine::from_config(cfg.clone()).expect("init SwapEngine");
    let src_path = cfg.repo_root.join("benchmarks/fixtures/src_portrait.png");
    let src_bgr = load_image_bgr(&src_path).expect("load source portrait");
    let src_res = engine
        .analyze_source(&src_bgr.data, src_bgr.width as u32, src_bgr.height as u32)
        .expect("analyze source");

    let engine_arc = Arc::new(Mutex::new(engine));
    let in_path = cfg.repo_root.join("benchmarks/fixtures/bench_720p.mp4");
    let out_path = tmp_dir.path().join("trimmed_2x.mp4");

    let mut params = SwapParams::default();
    params.restoration_enabled = false;

    let v_opts = VideoSwapOptions {
        trim_start_s: Some(0.5),
        trim_end_s: Some(2.0),
        upscale_2x: true,
        keep_audio: true,
        live_preview: false,
        ..VideoSwapOptions::default()
    };

    let (tx, rx) = crossbeam_channel::unbounded();
    let mut handle = start_video_job(
        Arc::clone(&engine_arc),
        None,
        VideoSwapRequest {
            input_path: in_path,
            output_path: out_path.clone(),
            source_id: Some(src_res.source_id),
            source_face_index: 0,
            swap_params: params,
            face_mappings: Vec::new(),
            video_options: v_opts,
            source_label: None,
        },
        tx,
    )
    .expect("start trimmed 2x job");

    while rx.recv().is_ok() {}
    let stats = handle.wait().expect("trim 2x wait");
    assert_eq!(stats.width, 2560);
    assert_eq!(stats.height, 1440);

    let probed = probe_video_info(&ffprobe, &out_path).expect("probe trimmed 2x");
    assert_eq!(probed.width, 2560);
    assert_eq!(probed.height, 1440);
    assert!((43..=47).contains(&probed.total_frames), "got {} frames", probed.total_frames);
    assert!(
        (probed.duration_s - 1.5).abs() <= 0.15,
        "expected ~1.5s duration, got {}",
        probed.duration_s
    );
    assert!(probed.has_audio);
    engine_arc.lock().unwrap().vram_manager().unload_all();
}

#[test]
fn test_e2e_single_image_and_gif_to_mp4() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = AppConfig::load();
    let ffmpeg = cfg.find_ffmpeg().expect("ffmpeg available");
    let ffprobe = cfg.find_ffprobe().expect("ffprobe available");

    let tmp_dir = TempTestDir::new("e2e_img_gif");
    let gallery = GalleryStore::new(tmp_dir.path(), 20);
    let mut engine = SwapEngine::from_config(cfg.clone()).expect("init SwapEngine");

    let src_path = cfg.repo_root.join("benchmarks/fixtures/src_portrait.png");
    let tgt_path = cfg.repo_root.join("benchmarks/fixtures/still_pair_lighting.png");
    let out_img_path = tmp_dir.path().join("swapped_still.png");

    let src_bgr = load_image_bgr(&src_path).expect("load source");
    let src_res = engine
        .analyze_source(&src_bgr.data, src_bgr.width as u32, src_bgr.height as u32)
        .expect("analyze source");

    let img_res = swap_single_image(
        &mut engine,
        ImageSwapRequest {
            target_path: tgt_path,
            output_path: Some(out_img_path.clone()),
            source_id: Some(src_res.source_id),
            source_face_index: 0,
            swap_params: SwapParams::default(),
            face_mappings: Vec::new(),
            source_label: Some("src_portrait.png".to_string()),
        },
        Some(&gallery),
    )
    .expect("swap_single_image");

    assert!(img_res.faces_detected >= 1);
    assert!(img_res.faces_swapped >= 1);
    assert_ne!(img_res.before_rgb, img_res.after_rgb);
    assert!(out_img_path.is_file());
    assert!(fs::metadata(&out_img_path).unwrap().len() > 10_000);
    assert_eq!(gallery.list_items().len(), 1);

    // Test animated GIF -> MP4 conversion
    let gif_path = tmp_dir.path().join("sample.gif");
    let mp4_out = tmp_dir.path().join("sample.mp4");
    {
        let f = fs::File::create(&gif_path).expect("create gif");
        let mut enc = image::codecs::gif::GifEncoder::new(f);
        let mut anim_frames = Vec::new();
        for i in 0..6u8 {
            let mut rgba = RgbaImage::new(128, 96);
            for (x, y, px) in rgba.enumerate_pixels_mut() {
                *px = image::Rgba([((x as u8).wrapping_add(i * 30)), (y as u8), 180, 255]);
            }
            anim_frames.push(AnimFrame::from_parts(
                rgba,
                0,
                0,
                Delay::from_numer_denom_ms(50, 1),
            ));
        }
        enc.encode_frames(anim_frames.into_iter())
            .expect("encode gif");
    }

    let gif_res = convert_gif_webp_to_mp4(&gif_path, Some(&mp4_out), &ffmpeg)
        .expect("convert_gif_webp_to_mp4");
    assert_eq!(gif_res.frames, 6);
    assert!(mp4_out.is_file());
    let probed_gif = probe_video_info(&ffprobe, &mp4_out).expect("probe gif mp4");
    assert_eq!(probed_gif.width, 128);
    assert_eq!(probed_gif.height, 96);
    assert_eq!(probed_gif.total_frames, 6);
}
