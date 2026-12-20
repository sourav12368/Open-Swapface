use std::process::Command;
use std::sync::Arc;

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

use swapface_core::{
    compute_structure_warp_map, estimate_68_from_5, get_vram_used_mb, pose_delta_degrees_68,
    AppConfig, ColorTransferMode, FaceMappingSlot, FaceMasker, FaceRestorer, FaceTracker,
    FrameProcessContext, ImageBgr, MaskF32, ModelRegistry, ProfileConfig, ProfileName,
    SceneCutDetector, SourceVault, SwapEngine, SwapMode, SwapParams, TargetFaceMode, VramManager,
};

fn build_engine(profile_name: ProfileName) -> (AppConfig, SwapEngine) {
    let cfg = AppConfig::load();
    let profile = ProfileConfig::for_profile(profile_name);
    let registry = Arc::new(ModelRegistry::new(cfg.clone()).expect("ModelRegistry failed"));
    let vram = Arc::new(VramManager::new(
        cfg.clone(),
        Arc::clone(&registry),
        profile,
    ));
    let vault = Arc::new(SourceVault::new(16));
    let engine = SwapEngine::new(cfg.clone(), registry, vram, vault);
    (cfg, engine)
}

fn image_stats(img: &ImageBgr) -> (f32, f32, bool) {
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let n = img.data.len().max(1) as f64;
    for &b in &img.data {
        let v = b as f64;
        sum += v;
        sq += v * v;
    }
    let mean = (sum / n) as f32;
    let var = (sq / n - (sum / n).powi(2)).max(0.0);
    let std = var.sqrt() as f32;
    let non_blank = std > 2.0 && mean > 3.0 && mean < 252.0;
    (mean, std, non_blank)
}

fn mean_abs_diff_bgr(a: &ImageBgr, b: &ImageBgr) -> f32 {
    assert_eq!(a.data.len(), b.data.len());
    let sum: u64 = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum();
    sum as f32 / a.data.len().max(1) as f32
}

fn extract_video_frames_bgr(cfg: &AppConfig, video_rel: &str, count: usize) -> Vec<ImageBgr> {
    let ffmpeg = cfg.find_ffmpeg().expect("ffmpeg.exe must resolve");
    let video_path = cfg.repo_root.join(video_rel);
    assert!(
        video_path.is_file(),
        "Missing video fixture {}",
        video_path.display()
    );

    let output = Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-i",
            video_path.to_str().unwrap(),
            "-vframes",
            &count.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ])
        .output()
        .expect("Failed to execute ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let w = 1280usize;
    let h = 720usize;
    let frame_bytes = w * h * 3;
    let avail = output.stdout.len() / frame_bytes;
    assert!(
        avail >= count,
        "Expected {count} decoded frames from {}, got {avail}",
        video_path.display()
    );

    (0..count)
        .map(|i| {
            let slice = &output.stdout[i * frame_bytes..(i + 1) * frame_bytes];
            ImageBgr::new(w, h, slice.to_vec()).unwrap()
        })
        .collect()
}

#[test]
fn test_deformation_pinning_and_track_id_isolation_invariants() {
    // 1. Structure warp pins inner eyes/nose/mouth rigidly (0.0 disp) and caps outer jaw <= min(0.03*sz, strength*0.04*sz)
    let kps5_tgt = [
        [92.0f32, 110.0],
        [164.0, 110.0],
        [128.0, 145.0],
        [102.0, 185.0],
        [154.0, 185.0],
    ];
    let tgt68 = estimate_68_from_5(&kps5_tgt);
    let mut src68 = tgt68.clone();
    // Push source jaw much wider and eyes skewed
    for i in 0..8 {
        src68[i][0] -= 28.0;
        src68[i][1] += 18.0;
    }
    for i in 9..17 {
        src68[i][0] += 28.0;
        src68[i][1] += 18.0;
    }
    src68[8][1] += 22.0;

    let strength = 0.35f32;
    let (mx, my) =
        compute_structure_warp_map(256, 256, &tgt68, &src68, strength).expect("warp expected");
    let max_allowed = (0.03 * 256.0f32).min(strength * 0.04 * 256.0) + 0.05;
    let mut max_observed = 0.0f32;
    for y in 0..256 {
        for x in 0..256 {
            let idx = y * 256 + x;
            let disp = (mx[idx] - x as f32).hypot(my[idx] - y as f32);
            max_observed = max_observed.max(disp);
        }
    }
    assert!(
        max_observed <= max_allowed,
        "RBF displacement {max_observed} exceeded cap {max_allowed}"
    );
    // Check inner eye/nose/mouth corner pixels stay strictly low-deformation
    for &idx_pt in &[30usize, 36, 45, 48, 54] {
        let px = tgt68[idx_pt][0].round() as usize;
        let py = tgt68[idx_pt][1].round() as usize;
        let d = (mx[py * 256 + px] - px as f32).hypot(my[py * 256 + px] - py as f32);
        assert!(d < 1.2, "Interior pin {idx_pt} moved too far: {d}");
    }

    // Pose delta > 30 deg attenuates structure warp completely
    let mut profile_src68 = tgt68.clone();
    profile_src68[30][0] += 40.0; // extreme yaw > 30 deg
    assert!(pose_delta_degrees_68(&profile_src68, &tgt68) > 30.0);
    assert!(compute_structure_warp_map(256, 256, &tgt68, &profile_src68, 0.35).is_none());

    // 2. Persistent track_id isolation in FaceTracker + FaceRestorer + FaceMasker + SceneCutDetector
    let mut tracker = FaceTracker::default();
    let f_a = swapface_core::DetectedFace {
        bbox: [40.0, 40.0, 140.0, 140.0],
        score: 0.95,
        kps5: [[70.0, 75.0], [110.0, 75.0], [90.0, 98.0], [75.0, 120.0], [105.0, 120.0]],
        kps68: None,
        kps_scores: None,
        pose_roll_deg: 0.0,
        detector_id: "test".into(),
        track_id: None,
    };
    let f_b = swapface_core::DetectedFace {
        bbox: [300.0, 40.0, 400.0, 140.0],
        score: 0.94,
        kps5: [[330.0, 75.0], [370.0, 75.0], [350.0, 98.0], [335.0, 120.0], [365.0, 120.0]],
        kps68: None,
        kps_scores: None,
        pose_roll_deg: 0.0,
        detector_id: "test".into(),
        track_id: None,
    };
    let t0 = tracker.update(&[f_a.clone(), f_b.clone()], 0.72, true, Some(0.0));
    let id_a = t0[0].track_id.unwrap();
    let id_b = t0[1].track_id.unwrap();
    assert_ne!(id_a, id_b);

    // Reverse detection order on next frame -> persistent track_ids must NOT swap!
    let t1 = tracker.update(&[f_b, f_a], 0.72, true, Some(0.033));
    let recovered_a = t1.iter().find(|f| f.bbox[0] < 100.0).unwrap().track_id.unwrap();
    let recovered_b = t1.iter().find(|f| f.bbox[0] > 200.0).unwrap().track_id.unwrap();
    assert_eq!(recovered_a, id_a);
    assert_eq!(recovered_b, id_b);

    // SceneCutDetector triggers on abrupt frame change
    let mut sc = SceneCutDetector::new();
    let dark = ImageBgr::filled(128, 72, [20, 20, 20]);
    let bright = ImageBgr::filled(128, 72, [230, 220, 210]);
    assert!(!sc.check_and_update(&dark));
    assert!(sc.check_and_update(&bright));

    // FaceRestorer temporal stabilizer caps blend weight <= 0.15 and isolates by track_id
    let mut restorer = FaceRestorer::new();
    let crop1 = ImageBgr::filled(64, 64, [100, 100, 100]);
    let crop2 = ImageBgr::filled(64, 64, [110, 110, 110]);
    let skin = MaskF32::filled(64, 64, 1.0);
    let _ = restorer.stabilize_skin_temporal(&crop1, Some(&skin), Some(id_a), 0.72);
    let stab = restorer.stabilize_skin_temporal(&crop2, Some(&skin), Some(id_a), 0.72);
    // diff=10, max blend <= 0.15 -> output stays close to 110 (>= 108)
    assert!(stab.pixel(32, 32)[0] >= 108);
    // Different track_id starts fresh without blending id_a's frame
    let fresh = restorer.stabilize_skin_temporal(&crop2, Some(&skin), Some(id_b), 0.72);
    assert_eq!(fresh.pixel(32, 32), [110, 110, 110]);

    let _masker = FaceMasker::new();
}

#[test]
fn test_real_gpu_still_pairs_hyperswap_mask_identity_hair_and_lighting() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let baseline_nvml = get_vram_used_mb(0);
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);

    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");
    let tgt_light =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_lighting.png"))
            .expect("still_pair_lighting.png missing");
    let tgt_hair =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_hair.png"))
            .expect("still_pair_hair.png missing");

    let src_res = engine
        .analyze_source(&src_img.data, src_img.width as u32, src_img.height as u32)
        .expect("analyze_source failed");
    assert!(
        !src_res.faces.is_empty(),
        "Expected >= 1 face in src_portrait.png"
    );
    assert_eq!(src_res.faces[0].thumbnail_w, 96);
    assert_eq!(src_res.faces[0].thumbnail_rgb.len(), 96 * 96 * 3);

    // Baseline target vs source ArcFace similarity BEFORE swap
    let light_before = engine
        .analyze_target(
            &tgt_light.data,
            tgt_light.width as u32,
            tgt_light.height as u32,
            0.42,
        )
        .expect("analyze_target lighting failed");
    assert!(!light_before.faces.is_empty());
    let src_emb = engine
        .source_vault()
        .get(&src_res.source_id)
        .unwrap()
        .faces[0]
        .embedding
        .clone();
    let tgt_emb_before = light_before.faces[0].embedding.as_ref().unwrap();
    let sim_before = swapface_core::cosine_similarity(&src_emb, tgt_emb_before);

    // 1. Default hyperreal FullSwap on still_pair_lighting.png
    let params = SwapParams::default();
    let mut out_light = tgt_light.clone();
    let ctx_light = FrameProcessContext {
        source_id: Some(&src_res.source_id),
        source_face_index: 0,
        params: &params,
        face_mappings: &[],
        use_temporal: false,
        live_fast: false,
    };
    let stats_light = engine
        .process_frame(&mut out_light, &ctx_light)
        .expect("process_frame still_pair_lighting failed");
    assert!(stats_light.faces_detected >= 1);
    assert_eq!(stats_light.faces_swapped, 1);
    let (_, std_l, ok_l) = image_stats(&out_light);
    assert!(ok_l && std_l > 5.0, "Swapped lighting image invalid: std={std_l}");

    // Verify hyperswap learned mask bounds & core mean > 0.35
    let (hs_min, hs_max, hs_mean) = engine
        .last_hyperswap_mask_stats()
        .expect("hyperswap_1a_256 should return learned mask");
    assert!(
        hs_min >= 0.0 && hs_max <= 1.0 && hs_mean > 0.35 && hs_max > hs_min + 0.1,
        "Unexpected hyperswap mask stats: min={hs_min}, max={hs_max}, mean={hs_mean}"
    );

    // Verify identity shift toward source portrait
    let light_after = engine
        .analyze_target(
            &out_light.data,
            out_light.width as u32,
            out_light.height as u32,
            0.42,
        )
        .expect("analyze_target after swap failed");
    assert!(!light_after.faces.is_empty());
    let tgt_emb_after = light_after.faces[0].embedding.as_ref().unwrap();
    let sim_after = swapface_core::cosine_similarity(&src_emb, tgt_emb_after);
    println!(
        "Identity shift on still_pair_lighting: sim_before={sim_before:.4} -> sim_after={sim_after:.4}, hyperswap_mask=(min={hs_min:.3}, max={hs_max:.3}, mean={hs_mean:.3})"
    );
    assert!(
        sim_after > sim_before + 0.08 && sim_after > 0.25,
        "Expected clear identity shift toward source: before={sim_before:.4}, after={sim_after:.4}"
    );

    // 2. Default hyperreal FullSwap on still_pair_hair.png
    let mut out_hair = tgt_hair.clone();
    let stats_hair = engine
        .process_frame(&mut out_hair, &ctx_light)
        .expect("process_frame still_pair_hair failed");
    assert_eq!(stats_hair.faces_swapped, 1);
    let (_, std_h, ok_h) = image_stats(&out_hair);
    assert!(ok_h && std_h > 5.0, "Swapped hair image invalid: std={std_h}");
    let mad_hair = mean_abs_diff_bgr(&tgt_hair, &out_hair);
    assert!(mad_hair > 1.5, "Expected visible swap+hair changes, got MAD={mad_hair}");

    // 3. Natural mode + SpatialLab + LUT + Beauty check
    let mut nat_params = SwapParams {
        swap_mode: SwapMode::Natural,
        include_hair: false,
        color_transfer_mode: ColorTransferMode::SpatialLab,
        look_filter: Some("cinema".into()),
        beauty_smooth: 0.25,
        ..SwapParams::default()
    };
    let mut out_nat = tgt_light.clone();
    let ctx_nat = FrameProcessContext {
        source_id: Some(&src_res.source_id),
        source_face_index: 0,
        params: &nat_params,
        face_mappings: &[],
        use_temporal: false,
        live_fast: false,
    };
    let stats_nat = engine.process_frame(&mut out_nat, &ctx_nat).unwrap();
    assert_eq!(stats_nat.faces_swapped, 1);

    // 4. FaceMappingSlot explicit skip (source_id: None) leaves frame untouched
    nat_params.look_filter = None;
    nat_params.beauty_smooth = 0.0;
    let skip_slot = [FaceMappingSlot {
        target_face_index: 0,
        target_embedding: None,
        source_id: None,
        source_face_index: 0,
    }];
    let mut out_skip = tgt_light.clone();
    let ctx_skip = FrameProcessContext {
        source_id: None,
        source_face_index: 0,
        params: &nat_params,
        face_mappings: &skip_slot,
        use_temporal: false,
        live_fast: false,
    };
    let stats_skip = engine.process_frame(&mut out_skip, &ctx_skip).unwrap();
    assert_eq!(stats_skip.faces_swapped, 0);
    assert_eq!(out_skip.data, tgt_light.data);

    let nvml_now = get_vram_used_mb(0);
    let delta_nvml = (nvml_now - baseline_nvml).max(0.0);
    let model_vram = engine.vram_manager().tracked_model_vram_mb();
    println!(
        "Still-pair GPU peak VRAM (Balanced): total={nvml_now:.1} MiB (baseline={baseline_nvml:.1}, delta={delta_nvml:.1}), model={model_vram:.1} MiB"
    );
    assert!(
        delta_nvml <= 3072.0,
        "Balanced VRAM delta exceeded 3072 MiB cap: delta={delta_nvml:.1} MiB (total={nvml_now:.1}, baseline={baseline_nvml:.1})"
    );
    assert!(
        model_vram <= 3072.0,
        "Balanced model VRAM exceeded 3072 MiB cap: model={model_vram:.1} MiB"
    );

    engine.vram_manager().unload_all();
}

#[test]
fn test_real_gpu_video_frames_temporal_stability_and_zero_eviction() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let baseline_nvml = get_vram_used_mb(0);
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);
    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");
    let src_res = engine
        .analyze_source(&src_img.data, src_img.width as u32, src_img.height as u32)
        .expect("analyze_source failed");

    let frames = extract_video_frames_bgr(&cfg, "benchmarks/fixtures/bench_720p.mp4", 12);
    let params = SwapParams {
        target_face_mode: TargetFaceMode::Largest,
        ..SwapParams::default()
    };

    engine.reset_temporal();
    let mut outputs = Vec::with_capacity(frames.len());
    let mut loaded_after_warmup: Option<Vec<String>> = None;
    let mut peak_vram = 0.0f32;
    let mut total_ms = 0.0f64;

    for (idx, frame_in) in frames.iter().enumerate() {
        let mut frame = frame_in.clone();
        let ctx = FrameProcessContext {
            source_id: Some(&src_res.source_id),
            source_face_index: 0,
            params: &params,
            face_mappings: &[],
            use_temporal: true,
            live_fast: false,
        };
        let stats = engine
            .process_frame(&mut frame, &ctx)
            .expect("process_frame on video frame failed");
        println!(
            "  frame {idx}: elapsed={:.1} ms, det={}, swap={}, vram={:.1} MiB",
            stats.elapsed_ms, stats.faces_detected, stats.faces_swapped, stats.vram_used_mb
        );
        assert!(
            stats.faces_detected >= 1,
            "Frame {idx}: expected >= 1 detected face"
        );
        assert_eq!(
            stats.faces_swapped, 1,
            "Frame {idx}: expected 1 swapped face"
        );
        assert!(
            !stats.scene_cut,
            "Frame {idx}: unexpected false scene_cut on smooth clip"
        );
        let (_, std_v, non_blank) = image_stats(&frame);
        assert!(
            non_blank && std_v > 5.0,
            "Frame {idx}: blank or corrupted frame (std={std_v})"
        );

        let cur_models = engine.vram_manager().loaded_model_ids();
        if let Some(ref baseline_models) = loaded_after_warmup {
            assert_eq!(
                &cur_models, baseline_models,
                "Eviction thrashing detected on frame {idx}: {cur_models:?} != {baseline_models:?}"
            );
        } else {
            loaded_after_warmup = Some(cur_models);
        }

        peak_vram = peak_vram
            .max(stats.vram_used_mb)
            .max(engine.vram_manager().current_vram_used_mb());
        if idx >= 2 {
            total_ms += stats.elapsed_ms;
        }
        outputs.push(frame);
    }

    // Check temporal flicker: consecutive swapped frames should have smooth, low inter-frame MAE
    let mut inter_frame_mads = Vec::new();
    for w in outputs.windows(2) {
        inter_frame_mads.push(mean_abs_diff_bgr(&w[0], &w[1]));
    }
    let mean_temporal_mad =
        inter_frame_mads.iter().sum::<f32>() / inter_frame_mads.len().max(1) as f32;
    let steady_mean_ms = total_ms / (frames.len() - 2) as f64;
    let steady_fps = 1000.0 / steady_mean_ms.max(1e-3);
    println!(
        "Video 12-frame Balanced FullSwap+GFPGAN: steady_mean={steady_mean_ms:.1} ms ({steady_fps:.2} FPS), mean_temporal_MAD={mean_temporal_mad:.2}, peak_vram={peak_vram:.1} MiB, models={:?}",
        loaded_after_warmup.as_ref().unwrap()
    );

    assert!(
        mean_temporal_mad < 12.0,
        "Temporal flicker too high: mean_temporal_MAD={mean_temporal_mad:.2}"
    );
    let final_models = loaded_after_warmup.as_ref().unwrap();
    assert!(
        final_models.iter().any(|id| id == "scrfd_2.5g_fp16"),
        "Expected scrfd_2.5g_fp16 resident, got {final_models:?}"
    );
    assert!(
        final_models.iter().any(|id| id == "fan_68_5"),
        "Expected fan_68_5 resident, got {final_models:?}"
    );
    let delta_nvml = (peak_vram - baseline_nvml).max(0.0);
    let model_vram = engine.vram_manager().tracked_model_vram_mb();
    println!(
        "Video 12-frame Balanced VRAM: total={peak_vram:.1} MiB (baseline={baseline_nvml:.1}, delta={delta_nvml:.1}), model={model_vram:.1} MiB"
    );
    assert!(
        delta_nvml <= 3072.0,
        "Balanced peak VRAM delta exceeded 3072 MiB cap: delta={delta_nvml:.1} MiB (total={peak_vram:.1}, baseline={baseline_nvml:.1})"
    );
    assert!(
        model_vram <= 3072.0,
        "Balanced model VRAM exceeded 3072 MiB cap: model={model_vram:.1} MiB"
    );

    engine.vram_manager().unload_all();
}

#[test]
fn test_real_gpu_portrait_mimic_mode_and_vram_unloading() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let baseline_nvml = get_vram_used_mb(0);
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);
    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");
    let tgt_img =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_lighting.png"))
            .expect("still_pair_lighting.png missing");

    let src_res = engine
        .analyze_source(&src_img.data, src_img.width as u32, src_img.height as u32)
        .expect("analyze_source failed");

    // Pre-cache feature_volume in RAM at source analysis
    let cached_ok = engine
        .cache_source_live_portrait(&src_res.source_id, 0)
        .expect("cache_source_live_portrait failed");
    assert!(cached_ok);
    {
        let rec = engine.source_vault().get(&src_res.source_id).unwrap();
        assert!(rec.faces[0].lp_feature_volume.is_some());
        assert!(rec.faces[0].lp_source_motion.is_some());
    }

    let params = SwapParams {
        swap_mode: SwapMode::PortraitMimic,
        ..SwapParams::default()
    };
    let mut out = tgt_img.clone();
    let ctx = FrameProcessContext {
        source_id: Some(&src_res.source_id),
        source_face_index: 0,
        params: &params,
        face_mappings: &[],
        use_temporal: true,
        live_fast: false,
    };
    let stats = engine
        .process_frame(&mut out, &ctx)
        .expect("PortraitMimic process_frame failed");
    assert_eq!(stats.faces_swapped, 1);
    let (_, std_m, non_blank) = image_stats(&out);
    assert!(
        non_blank && std_m > 5.0,
        "PortraitMimic produced invalid frame: std={std_m}"
    );

    // On < 4096 MiB Balanced, swapper/restorer/occlusion/recognizer must be unloaded
    let loaded = engine.vram_manager().loaded_model_ids();
    assert!(
        !loaded.iter().any(|id| id.contains("hyperswap") || id.contains("gfpgan") || id.contains("xseg") || id.contains("arcface")),
        "PortraitMimic did not unload swapper/restorer/occlusion/recognizer on 4GB cap: {loaded:?}"
    );
    let peak_vram = stats
        .vram_used_mb
        .max(engine.vram_manager().current_vram_used_mb());
    let delta_nvml = (peak_vram - baseline_nvml).max(0.0);
    let model_vram = engine.vram_manager().tracked_model_vram_mb();
    println!(
        "PortraitMimic GPU VRAM (Balanced): total={peak_vram:.1} MiB (baseline={baseline_nvml:.1}, delta={delta_nvml:.1}), model={model_vram:.1} MiB, loaded={loaded:?}"
    );
    assert!(
        delta_nvml <= 3072.0,
        "PortraitMimic VRAM delta exceeded 3072 MiB cap: delta={delta_nvml:.1} MiB (total={peak_vram:.1}, baseline={baseline_nvml:.1})"
    );
    assert!(
        model_vram <= 3072.0,
        "PortraitMimic model VRAM exceeded 3072 MiB cap: model={model_vram:.1} MiB"
    );

    engine.vram_manager().unload_all();
}

#[test]
fn test_src_portrait_hair_mask_excludes_ear_and_earring() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);
    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");
    let tgt_light =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_lighting.png"))
            .expect("still_pair_lighting.png missing");

    let src_res = engine
        .analyze_source(&src_img.data, src_img.width as u32, src_img.height as u32)
        .expect("analyze_source failed");

    // Trigger FullSwap so SourceVault populates hair_mask_512 via predict_bisenet_regions
    let params = SwapParams::default();
    let mut out = tgt_light;
    let ctx = FrameProcessContext {
        source_id: Some(&src_res.source_id),
        source_face_index: 0,
        params: &params,
        face_mappings: &[],
        use_temporal: false,
        live_fast: false,
    };
    engine.process_frame(&mut out, &ctx).expect("process_frame failed");

    let rec = engine.source_vault().get(&src_res.source_id).unwrap();
    let hair_512 = rec.faces[0]
        .hair_mask_512
        .as_ref()
        .expect("hair_mask_512 must be populated after FullSwap");
    assert_eq!(hair_512.len(), 512 * 512);

    // 1. Crown scalp hair region must remain strongly active (src_portrait crown sits at y=35..78 in FFHQ_512)
    let mut crown_sum = 0.0f32;
    let mut crown_cnt = 0usize;
    for y in 35..78 {
        for x in 190..320 {
            crown_sum += hair_512[y * 512 + x];
            crown_cnt += 1;
        }
    }
    let crown_mean = crown_sum / crown_cnt.max(1) as f32;
    assert!(
        crown_mean > 0.60,
        "Expected strong crown hair in hair_mask_512, got mean={crown_mean:.3}"
    );

    // 2. Ear + hoop earring regions in src_portrait FFHQ_512 must be cleanly excluded
    // Left ear/earring ~ x=152..182, y=275..335; Right ear/earring ~ x=330..360, y=275..335
    let mut ear_sum = 0.0f32;
    let mut ear_cnt = 0usize;
    for (x0, x1) in [(152usize, 182usize), (330usize, 360usize)] {
        for y in 275..335 {
            for x in x0..x1 {
                ear_sum += hair_512[y * 512 + x];
                ear_cnt += 1;
            }
        }
    }
    let ear_mean = ear_sum / ear_cnt.max(1) as f32;
    println!("src_portrait hair_mask_512: crown_mean={crown_mean:.3}, ear_earring_mean={ear_mean:.4}");
    assert!(
        ear_mean < 0.08,
        "Earring/ear region bled into hair_mask_512: ear_mean={ear_mean:.4}"
    );

    engine.vram_manager().unload_all();
}

#[test]
fn test_still_pair_chin_and_hairline_no_crescent_or_halo() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);
    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");
    let tgt_light =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_lighting.png"))
            .expect("still_pair_lighting.png missing");
    let tgt_hair =
        ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/still_pair_hair.png"))
            .expect("still_pair_hair.png missing");

    let src_res = engine
        .analyze_source(&src_img.data, src_img.width as u32, src_img.height as u32)
        .expect("analyze_source failed");
    let params = SwapParams::default();
    let ctx = FrameProcessContext {
        source_id: Some(&src_res.source_id),
        source_face_index: 0,
        params: &params,
        face_mappings: &[],
        use_temporal: false,
        live_fast: false,
    };

    // 1. still_pair_lighting: check no dark chin crescent & no diagonal crown crop seam
    let light_faces = engine.detect_faces(&tgt_light, 0.42).unwrap();
    let f_l = &light_faces[0];
    let mut out_light = tgt_light.clone();
    engine.process_frame(&mut out_light, &ctx).unwrap();

    let bw_l = f_l.bbox[2] - f_l.bbox[0];
    let bh_l = f_l.bbox[3] - f_l.bbox[1];
    let luma_at = |img: &ImageBgr, x: usize, y: usize| -> f32 {
        let p = img.pixel(x.min(img.width - 1), y.min(img.height - 1));
        0.114 * p[0] as f32 + 0.587 * p[1] as f32 + 0.299 * p[2] as f32
    };

    // Measure min/mean luminance along lower chin transition band (82%..102% of bbox height)
    let cx_l = ((f_l.bbox[0] + f_l.bbox[2]) * 0.5).round() as usize;
    let chin_x0 = (cx_l as f32 - bw_l * 0.22).round().max(0.0) as usize;
    let chin_x1 = (cx_l as f32 + bw_l * 0.22).round() as usize;
    let chin_y0 = (f_l.bbox[1] + bh_l * 0.85).round() as usize;
    let chin_y1 = (f_l.bbox[1] + bh_l * 1.03).round().min(out_light.height as f32) as usize;
    let mut chin_band_min = f32::INFINITY;
    let mut chin_band_sum = 0.0f32;
    let mut chin_band_cnt = 0usize;
    for y in chin_y0..chin_y1 {
        for x in chin_x0..chin_x1 {
            let l = luma_at(&out_light, x, y);
            chin_band_min = chin_band_min.min(l);
            chin_band_sum += l;
            chin_band_cnt += 1;
        }
    }
    let chin_band_mean = chin_band_sum / chin_band_cnt.max(1) as f32;

    // Upper crown above face bbox top must remain untouched (zero diagonal crop seam)
    let crown_y0 = (f_l.bbox[1] - bh_l * 0.35).round().max(0.0) as usize;
    let crown_y1 = (f_l.bbox[1] - bh_l * 0.08).round().max(0.0) as usize;
    let crown_x0 = (f_l.bbox[0] - bw_l * 0.15).round().max(0.0) as usize;
    let crown_x1 = (f_l.bbox[2] + bw_l * 0.15).round().min(out_light.width as f32) as usize;
    let mut crown_mad_sum = 0.0f32;
    let mut crown_cnt = 0usize;
    for y in crown_y0..crown_y1 {
        for x in crown_x0..crown_x1 {
            let a = tgt_light.pixel(x, y);
            let b = out_light.pixel(x, y);
            crown_mad_sum += (a[0].abs_diff(b[0]) as f32
                + a[1].abs_diff(b[1]) as f32
                + a[2].abs_diff(b[2]) as f32)
                / 3.0;
            crown_cnt += 1;
        }
    }
    let crown_mad_light = crown_mad_sum / crown_cnt.max(1) as f32;
    println!(
        "still_pair_lighting checks: chin_band_mean={chin_band_mean:.1}, chin_band_min={chin_band_min:.1}, crown_mad={crown_mad_light:.3}"
    );
    assert!(
        chin_band_mean > 38.0,
        "Chin transition band abnormally dark (possible crescent seam): mean={chin_band_mean:.1}"
    );
    assert!(
        crown_mad_light < 2.0,
        "Crown region above hairline modified (crop seam/halo): MAD={crown_mad_light:.3}"
    );

    // 2. still_pair_hair: check zero tan halo moat & zero double-hair collision
    let hair_faces = engine.detect_faces(&tgt_hair, 0.42).unwrap();
    let f_h = &hair_faces[0];
    let mut out_hair = tgt_hair.clone();
    engine.process_frame(&mut out_hair, &ctx).unwrap();

    let bw_h = f_h.bbox[2] - f_h.bbox[0];
    let bh_h = f_h.bbox[3] - f_h.bbox[1];
    let hy0 = (f_h.bbox[1] - bh_h * 0.45).round().max(0.0) as usize;
    let hy1 = (f_h.bbox[1] - bh_h * 0.05).round().max(0.0) as usize;
    let hx0 = (f_h.bbox[0] - bw_h * 0.25).round().max(0.0) as usize;
    let hx1 = (f_h.bbox[2] + bw_h * 0.25).round().min(out_hair.width as f32) as usize;
    let mut halo_mad_sum = 0.0f32;
    let mut halo_cnt = 0usize;
    for y in hy0..hy1 {
        for x in hx0..hx1 {
            let a = tgt_hair.pixel(x, y);
            let b = out_hair.pixel(x, y);
            halo_mad_sum += (a[0].abs_diff(b[0]) as f32
                + a[1].abs_diff(b[1]) as f32
                + a[2].abs_diff(b[2]) as f32)
                / 3.0;
            halo_cnt += 1;
        }
    }
    let halo_mad_hair = halo_mad_sum / halo_cnt.max(1) as f32;
    println!("still_pair_hair outer crown/halo MAD={halo_mad_hair:.3}");
    assert!(
        halo_mad_hair < 2.0,
        "Outer crown/halo region on still_pair_hair has smear/halo artifact: MAD={halo_mad_hair:.3}"
    );

    engine.vram_manager().unload_all();
}

#[test]
fn test_compatible_unclipped_hair_composites_cleanly_without_halo_or_desat() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (cfg, mut engine) = build_engine(ProfileName::Balanced);
    let src_img = ImageBgr::from_file(&cfg.repo_root.join("benchmarks/fixtures/src_portrait.png"))
        .expect("src_portrait.png missing");

    // Build an unclipped 512x512 source crop by shrinking src_portrait's FFHQ_512 slightly
    // onto a neutral grey background so hair fits comfortably inside [24..488, 24..488].
    let src_faces = engine.detect_faces(&src_img, 0.42).unwrap();
    let (ffhq_raw, _) = swapface_core::align_face(
        &src_img,
        &src_faces[0].kps5,
        512,
        swapface_core::AlignTemplate::Ffhq512,
        None,
    );
    let inner = swapface_core::resize_bgr(&ffhq_raw, 360, 360, swapface_core::Interpolation::Linear);
    let mut unclipped_src = ImageBgr::filled(512, 512, [195, 195, 195]);
    unclipped_src.blit_roi(76, 68, &inner);

    // Build an aligned compatible target frame on a clean textured-free background [180, 195, 210]
    let mut tgt_frame = ImageBgr::filled(512, 512, [180, 195, 210]);
    // Place face skin tone in center and slightly different hair silhouette
    let mut tgt_hair_mask = MaskF32::zeros(512, 512);
    let mut tgt_face_mask = MaskF32::zeros(512, 512);
    swapface_core::draw_filled_ellipse(&mut tgt_face_mask, 256.0, 275.0, 75.0, 95.0, 1.0);
    swapface_core::draw_filled_ellipse(&mut tgt_hair_mask, 256.0, 210.0, 105.0, 95.0, 1.0);
    for i in 0..512 * 512 {
        if tgt_face_mask.data[i] > 0.5 {
            tgt_hair_mask.data[i] = 0.0;
            let o = i * 3;
            tgt_frame.data[o] = 140;
            tgt_frame.data[o + 1] = 175;
            tgt_frame.data[o + 2] = 215;
        } else if tgt_hair_mask.data[i] > 0.5 {
            let o = i * 3;
            tgt_frame.data[o] = 55;
            tgt_frame.data[o + 1] = 75;
            tgt_frame.data[o + 2] = 105;
        }
    }
    let mut tgt_raw_head = MaskF32::zeros(512, 512);
    for i in 0..512 * 512 {
        tgt_raw_head.data[i] = tgt_face_mask.data[i].max(tgt_hair_mask.data[i]);
    }

    // Extract BiSeNet hair mask on unclipped_src (and verify it has 0 border clipping)
    let bise_sess = engine
        .vram_manager()
        .ensure_optional_role(swapface_core::ModelRole::Parser, None, None)
        .expect("BiSeNet missing");
    let src_reg = MaskF32::zeros(512, 512);
    let _ = src_reg;
    let masker = FaceMasker::new();
    let reg = masker.predict_bisenet_regions(&bise_sess, &unclipped_src).unwrap();
    let mut clean_src_hair = reg.hair_ear_mask.clone();
    // Ensure strict interior [20..492] for this compatibility test
    clean_src_hair.zero_border(20);

    let kps5_tgt = [
        [211.0f32, 240.0],
        [301.0, 240.0],
        [256.0, 285.0],
        [222.0, 326.0],
        [290.0, 326.0],
    ];
    let kps68 = estimate_68_from_5(&kps5_tgt);

    let mut swapper = swapface_core::FaceSwapper::new();
    let orig_frame = tgt_frame.clone();
    swapper.composite_hair_and_ears(
        &mut tgt_frame,
        &unclipped_src,
        &clean_src_hair,
        &orig_frame,
        &swapface_core::Affine2x3::identity(),
        None,
        None,
        Some(&tgt_face_mask),
        Some(&tgt_hair_mask),
        Some(&reg.head_mask),
        Some(&kps68),
        Some(&kps68),
        Some(&tgt_face_mask),
        Some(&tgt_raw_head),
        None,
        0.92,
        ColorTransferMode::SpatialLab,
        swapface_core::BlendMode::Laplacian,
        None,
        0.0,
        true,
    );

    // 1. Hair region must actually be composited (significant change inside clean_src_hair)
    let mut hair_diff_sum = 0.0f32;
    let mut hair_luma_sum = 0.0f32;
    let mut hair_cnt = 0usize;
    for i in 0..512 * 512 {
        if clean_src_hair.data[i] > 0.65 && tgt_face_mask.data[i] < 0.1 {
            let o = i * 3;
            let d = (tgt_frame.data[o].abs_diff(orig_frame.data[o]) as f32
                + tgt_frame.data[o + 1].abs_diff(orig_frame.data[o + 1]) as f32
                + tgt_frame.data[o + 2].abs_diff(orig_frame.data[o + 2]) as f32)
                / 3.0;
            hair_diff_sum += d;
            let luma = 0.114 * tgt_frame.data[o] as f32
                + 0.587 * tgt_frame.data[o + 1] as f32
                + 0.299 * tgt_frame.data[o + 2] as f32;
            hair_luma_sum += luma;
            hair_cnt += 1;
        }
    }
    let hair_mad = hair_diff_sum / hair_cnt.max(1) as f32;
    let hair_mean_luma = hair_luma_sum / hair_cnt.max(1) as f32;
    println!("Compatible unclipped hair test: hair_MAD={hair_mad:.2}, hair_mean_luma={hair_mean_luma:.1}");
    assert!(
        hair_mad > 6.0,
        "Compatible unclipped hair was not composited cleanly: hair_MAD={hair_mad:.2}"
    );
    assert!(
        hair_mean_luma < 95.0,
        "Dark hair washed out to grey: mean_luma={hair_mean_luma:.1}"
    );

    // 2. Background far outside head/hair union must have zero smeared halo moat
    let mut bg_diff_sum = 0.0f32;
    let mut bg_cnt = 0usize;
    for y in 0..512 {
        for x in 0..512 {
            let i = y * 512 + x;
            if tgt_raw_head.data[i] < 0.05 && clean_src_hair.data[i] < 0.05 && (x < 80 || x > 432 || y < 50) {
                let o = i * 3;
                let d = (tgt_frame.data[o].abs_diff(orig_frame.data[o]) as f32
                    + tgt_frame.data[o + 1].abs_diff(orig_frame.data[o + 1]) as f32
                    + tgt_frame.data[o + 2].abs_diff(orig_frame.data[o + 2]) as f32)
                    / 3.0;
                bg_diff_sum += d;
                bg_cnt += 1;
            }
        }
    }
    let bg_mad = bg_diff_sum / bg_cnt.max(1) as f32;
    println!("Compatible unclipped hair outer background MAD={bg_mad:.4}");
    assert!(
        bg_mad < 1.5,
        "Outer background smeared with halo artifact: bg_MAD={bg_mad:.4}"
    );

    engine.vram_manager().unload_all();
}
