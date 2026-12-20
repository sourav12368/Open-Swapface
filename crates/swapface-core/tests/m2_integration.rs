use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ort::value::{Tensor, TensorElementType};
use swapface_core::{
    align_face, apply_beauty_postprocess, apply_color_transfer, bgr_pixel_to_lab_f32,
    bgr_to_lab_f32, config::init_rayon_pool, extract_emap_from_file, extract_initializer_f32,
    extrapolate_border_colors, feather_mask_distance, get_vram_used_mb, inspect_onnx_bytes,
    inspect_onnx_file,
    is_untouched_legacy_defaults, lab_f32_to_bgr, lab_f32_to_bgr_f32, laplacian_pyramid_blend,
    pyr_down_f32, pyr_up_f32, transfer_scene_skin_grain, weighted_umeyama_2d, Affine2x3,
    AlignTemplate, AppConfig, AppSettingsPayload, BeautyParams, ColorTransferMode, CubeLut,
    GalleryStore, ImageBgr, ImageF32, JobKind, LutCache, MaskF32, ModelRegistry, ModelRole,
    ProfileConfig, ProfileName, SettingsStore, SourceFaceRecord, SourcePortraitRecord, SourceVault,
    SwapParams, TelemetryService, VramManager,
};

fn repo_config() -> AppConfig {
    let cfg = AppConfig::load();
    assert!(
        cfg.manifest_path.is_file(),
        "Expected models/manifest.json at {}",
        cfg.manifest_path.display()
    );
    cfg
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("oswf_m2_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn encode_varint(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn encode_len_field(field_num: u32, payload: &[u8], out: &mut Vec<u8>) {
    encode_varint(((field_num as u64) << 3) | 2, out);
    encode_varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

#[test]
fn test_config_paths_profiles_and_rayon_cap() {
    let workers = init_rayon_pool(8);
    assert!(workers >= 1 && workers <= 8, "rayon workers = {workers}");

    let cfg = repo_config();
    assert!(cfg.manifest_path.is_file());
    assert!(cfg.runtime_dir.join("onnxruntime.dll").is_file());
    let ffmpeg = cfg.find_ffmpeg().expect("ffmpeg.exe should resolve");
    let ffprobe = cfg.find_ffprobe().expect("ffprobe.exe should resolve");
    assert!(ffmpeg.is_file(), "ffmpeg missing: {}", ffmpeg.display());
    assert!(ffprobe.is_file(), "ffprobe missing: {}", ffprobe.display());

    let eco = ProfileConfig::for_profile(ProfileName::Eco);
    assert_eq!(eco.vram_cap_mb, 2200);
    assert_eq!(eco.live_fps, 20);
    assert_eq!(eco.detect_every_n, 3);
    assert!(!eco.restorer_allowed);
    assert_eq!(eco.intra_threads, 2);
    assert_eq!(eco.nvenc_preset, "p2");

    let bal = ProfileConfig::for_profile(ProfileName::Balanced);
    assert_eq!(bal.vram_cap_mb, 3072);
    assert_eq!(bal.live_fps, 30);
    assert_eq!(bal.detect_every_n, 1);
    assert_eq!(bal.detect_every_n_cpu, 2);
    assert!(bal.restorer_allowed);
    assert_eq!(bal.intra_threads, 4);
    assert_eq!(bal.nvenc_preset, "p4");

    let turbo = ProfileConfig::for_profile(ProfileName::Turbo);
    assert_eq!(turbo.vram_cap_mb, 3276);
    assert_eq!(turbo.live_fps, 60);
    assert_eq!(turbo.detect_every_n, 1);
    assert!(turbo.restorer_allowed);
    assert_eq!(turbo.intra_threads, 6);
    assert_eq!(turbo.nvenc_preset, "p1");

    let sp = SwapParams::default();
    assert_eq!(sp.color_transfer_mode, ColorTransferMode::SpatialLab);
    assert!(sp.hold_lost_face);
    assert!((sp.face_detection_threshold - 0.42).abs() < 1e-5);
    assert!((sp.face_tracking_smoothing - 0.72).abs() < 1e-5);
    assert!((sp.restorer_detail_boost - 0.55).abs() < 1e-5);
    assert!((sp.face_structure_strength - 0.35).abs() < 1e-5);
}

#[test]
fn test_settings_migration_and_gallery_and_vault() {
    let dir = temp_test_dir("storage");
    let settings_path = dir.join("settings.json");

    // 1. Exact untouched legacy tuple -> auto-migrate & persist
    let legacy_json = serde_json::json!({
        "output_dir": dir.to_string_lossy(),
        "face_detection_threshold": 0.5,
        "face_tracking_smoothing": 0.65,
        "restorer_detail_boost": 0.5,
        "color_transfer_mode": "lab",
        "hold_lost_face": false,
        "nvenc_hq": true,
        "live_preview": true,
        "auto_rotate": false,
        "prefer_fp16": true
    });
    fs::write(&settings_path, serde_json::to_string_pretty(&legacy_json).unwrap()).unwrap();

    let store = SettingsStore::new(&dir).unwrap();
    let migrated = store.get();
    assert_eq!(migrated.color_transfer_mode, ColorTransferMode::SpatialLab);
    assert!(migrated.hold_lost_face);
    assert!((migrated.face_detection_threshold - 0.42).abs() < 1e-4);
    assert!((migrated.face_tracking_smoothing - 0.72).abs() < 1e-4);
    assert!((migrated.restorer_detail_boost - 0.55).abs() < 1e-4);
    assert!(!is_untouched_legacy_defaults(&migrated));

    // Confirm persisted to disk
    let reloaded_raw: AppSettingsPayload =
        serde_json::from_str(&fs::read_to_string(&settings_path).unwrap()).unwrap();
    assert_eq!(reloaded_raw.color_transfer_mode, ColorTransferMode::SpatialLab);

    // 2. User-edited custom values must NOT be overwritten
    let custom_dir = temp_test_dir("storage_custom");
    let custom_json = serde_json::json!({
        "output_dir": custom_dir.to_string_lossy(),
        "face_detection_threshold": 0.55,
        "face_tracking_smoothing": 0.65,
        "restorer_detail_boost": 0.5,
        "color_transfer_mode": "lab",
        "hold_lost_face": false
    });
    fs::write(
        custom_dir.join("settings.json"),
        serde_json::to_string_pretty(&custom_json).unwrap(),
    )
    .unwrap();
    let custom_store = SettingsStore::new(&custom_dir).unwrap();
    let custom = custom_store.get();
    assert_eq!(custom.color_transfer_mode, ColorTransferMode::Lab);
    assert!(!custom.hold_lost_face);
    assert!((custom.face_detection_threshold - 0.55).abs() < 1e-4);

    // 3. GalleryStore add / list / delete / unique IDs on rapid consecutive calls
    let gallery = GalleryStore::new(&dir, 10);
    let item = gallery
        .record(
            JobKind::Video,
            "C:\\tmp\\out.mp4",
            None,
            Some(120),
            Some(1234.5),
            Some(1280),
            Some(720),
            Some("src1".into()),
        )
        .unwrap();
    let mut rapid_ids = std::collections::HashSet::new();
    rapid_ids.insert(item.id.clone());
    assert_ne!(item.id, "000000000000");
    assert_eq!(item.id.len(), 12);
    for i in 0..8 {
        let extra = gallery
            .record(
                JobKind::Image,
                format!("C:\\tmp\\out_{i}.png"),
                None,
                Some(1),
                Some(12.0),
                Some(512),
                Some(512),
                Some("src1".into()),
            )
            .unwrap();
        assert_eq!(extra.id.len(), 12);
        assert_ne!(extra.id, "000000000000");
        assert!(
            rapid_ids.insert(extra.id.clone()),
            "duplicate gallery ID generated: {}",
            extra.id
        );
    }
    assert_eq!(gallery.list_items().len(), 9);
    assert_eq!(gallery.list_items().last().unwrap().id, item.id);
    for id in &rapid_ids {
        assert!(gallery.delete(id).unwrap());
    }
    assert!(gallery.list_items().is_empty());

    // 4. SourceVault
    let vault = SourceVault::new(4);
    let rec = SourcePortraitRecord {
        source_id: "portrait_a".to_string(),
        label: Some("Alice".to_string()),
        width: 512,
        height: 512,
        faces: vec![SourceFaceRecord {
            summary: swapface_core::DetectedFaceSummary {
                index: 0,
                bbox: [100.0, 100.0, 400.0, 400.0],
                score: 0.99,
                thumbnail_b64: String::new(),
                thumbnail_rgb: Vec::new(),
                thumbnail_w: 0,
                thumbnail_h: 0,
            },
            embedding: vec![0.1; 512],
            kps5: [[180.0, 220.0], [320.0, 220.0], [250.0, 300.0], [195.0, 370.0], [305.0, 370.0]],
            kps68: None,
            kps68_ffhq_512: None,
            ffhq_512_bgr: None,
            hair_mask_512: None,
            head_mask_512: None,
            lp_feature_volume: None,
            lp_source_motion: None,
        }],
    };
    vault.insert(rec);
    assert_eq!(vault.len(), 1);
    assert!(vault.get("portrait_a").is_some());

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&custom_dir);
}

#[test]
fn test_onnx_pb_synthetic_raw_and_float_data_plus_real_emap() {
    // Build a synthetic ModelProto containing:
    // - initializer "t_f32_float_data" (dims=[2,2], data_type=1, float_data=[1.5, -2.5, 3.25, 4.5])
    // - initializer "t_f16_raw_data" (dims=[2,2], data_type=10, raw_data=4 half::f16 LE)
    let mut t1 = Vec::new();
    // dims = [2, 2] packed
    let mut dims_packed = Vec::new();
    encode_varint(2, &mut dims_packed);
    encode_varint(2, &mut dims_packed);
    encode_len_field(1, &dims_packed, &mut t1);
    // data_type = 1 (FLOAT)
    encode_varint((2 << 3) | 0, &mut t1);
    encode_varint(1, &mut t1);
    // float_data unpacked (wire_type 5)
    for &v in &[1.5f32, -2.5, 3.25, 4.5] {
        encode_varint((4 << 3) | 5, &mut t1);
        t1.extend_from_slice(&v.to_le_bytes());
    }
    encode_len_field(8, b"t_f32_float_data", &mut t1);

    let mut t2 = Vec::new();
    encode_len_field(1, &dims_packed, &mut t2);
    encode_varint((2 << 3) | 0, &mut t2);
    encode_varint(10, &mut t2); // FLOAT16
    let mut raw16 = Vec::new();
    for &v in &[0.5f32, -1.0, 2.0, 0.25] {
        raw16.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    encode_len_field(9, &raw16, &mut t2);
    encode_len_field(8, b"t_f16_raw_data", &mut t2);

    let mut graph = Vec::new();
    encode_len_field(5, &t1, &mut graph);
    encode_len_field(5, &t2, &mut graph);
    let mut model = Vec::new();
    encode_varint((1 << 3) | 0, &mut model);
    encode_varint(8, &mut model);
    encode_len_field(7, &graph, &mut model);

    let summary = inspect_onnx_bytes(&model).unwrap();
    assert_eq!(summary.initializers.len(), 2);
    assert_eq!(summary.fp32_initializer_count, 1);
    assert_eq!(summary.fp16_initializer_count, 1);

    let (d1, v1) = extract_initializer_f32(&model, "t_f32_float_data")
        .unwrap()
        .unwrap();
    assert_eq!(d1, vec![2, 2]);
    assert_eq!(v1, vec![1.5, -2.5, 3.25, 4.5]);

    let (d2, v2) = extract_initializer_f32(&model, "t_f16_raw_data")
        .unwrap()
        .unwrap();
    assert_eq!(d2, vec![2, 2]);
    assert_eq!(v2, vec![0.5, -1.0, 2.0, 0.25]);

    // Real ONNX inspection & inswapper_128_fp16.onnx (512, 512) emap extraction
    let cfg = repo_config();
    let inswapper_path = cfg.checkpoints_dir.join("inswapper_128_fp16.onnx");
    let ins_summary = inspect_onnx_file(&inswapper_path).unwrap();
    assert!(ins_summary.inputs.len() >= 2);
    assert!(!ins_summary.outputs.is_empty());

    let emap = extract_emap_from_file(&inswapper_path)
        .unwrap()
        .expect("inswapper_128_fp16.onnx should contain (512, 512) emap");
    assert_eq!(emap.dim(), (512, 512));
    assert!(emap.iter().all(|v| v.is_finite()));
    let frob: f32 = emap.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(frob > 1.0, "emap Frobenius norm should be non-trivial, got {frob}");
}

#[test]
fn test_registry_offline_verification_and_fp16_preference() {
    let cfg = repo_config();
    let registry = ModelRegistry::new(cfg).unwrap();
    let models = registry.list_models();
    assert!(!models.is_empty());

    let det = registry
        .find_default_for_role(ModelRole::Detector, false, true, None)
        .expect("verified fp16 detector expected");
    assert_eq!(det.id, "scrfd_2.5g_fp16");
    assert!(det.verified);

    let parser = registry
        .find_default_for_role(ModelRole::Parser, false, true, None)
        .expect("verified fp16 parser expected");
    assert_eq!(parser.id, "bisenet_resnet_34_fp16");
    assert!(parser.verified);

    let restorer = registry
        .find_default_for_role(ModelRole::Restorer, false, true, None)
        .expect("gfpgan_1.4 expected");
    assert_eq!(restorer.id, "gfpgan_1.4");
    assert_eq!(restorer.precision, "fp32");
    assert!(!restorer.can_optimize_fp16());
}

#[test]
fn test_imgproc_umeyama_affine_pyramid_lab_border_extrapolation() {
    // 1. Weighted Umeyama 2D similarity accuracy
    let src = [
        [10.0f32, 20.0],
        [50.0, 20.0],
        [30.0, 45.0],
        [16.0, 62.0],
        [44.0, 62.0],
    ];
    let theta = 0.37f32; // ~21.2 deg
    let scale = 1.45f32;
    let tx = 31.5f32;
    let ty = -12.25f32;
    let true_m = Affine2x3::from_rows(
        [scale * theta.cos(), -scale * theta.sin(), tx],
        [scale * theta.sin(), scale * theta.cos(), ty],
    );
    let dst: Vec<[f32; 2]> = true_m.transform_points(&src);
    let weights = [1.20, 1.20, 1.00, 0.80, 0.80];
    let est = weighted_umeyama_2d(&src, &dst, Some(&weights)).expect("umeyama should fit");
    for (r0, r1) in true_m.m.iter().zip(est.m.iter()) {
        for (&a, &b) in r0.iter().zip(r1.iter()) {
            assert!((a - b).abs() < 1e-4, "Umeyama mismatch: {a} vs {b}");
        }
    }
    let inv = est.invert().unwrap();
    let prod = est.compose(&inv);
    assert!((prod.m[0][0] - 1.0).abs() < 1e-4);
    assert!(prod.m[0][1].abs() < 1e-4);
    assert!(prod.m[0][2].abs() < 1e-4);
    assert!(prod.m[1][0].abs() < 1e-4);
    assert!((prod.m[1][1] - 1.0).abs() < 1e-4);
    assert!(prod.m[1][2].abs() < 1e-4);

    // Also test align_face produces aligned image & valid affine
    let canvas = ImageBgr::filled(256, 256, [120, 140, 160]);
    let (aligned, m_align) = align_face(&canvas, &src, 112, AlignTemplate::Arcface, None);
    assert_eq!((aligned.width, aligned.height), (112, 112));
    assert!(m_align.scale() > 0.1);

    // 2. Arbitrary odd-dimension (173x197) pyr_down / pyr_up & laplacian_pyramid_blend
    let odd_w = 173usize;
    let odd_h = 197usize;
    let const_f = ImageF32::filled(odd_w, odd_h, 3, 123.5);
    let down1 = pyr_down_f32(&const_f);
    assert_eq!((down1.width, down1.height), (87, 99));
    let up1 = pyr_up_f32(&down1, odd_w, odd_h);
    assert_eq!((up1.width, up1.height), (odd_w, odd_h));
    for &v in &up1.data {
        assert!((v - 123.5).abs() < 1e-3, "Constant pyr reconstruction drift: {v}");
    }

    let mut src_roi = ImageBgr::zeros(odd_w, odd_h);
    let mut dst_roi = ImageBgr::zeros(odd_w, odd_h);
    let mut alpha_roi = MaskF32::zeros(odd_w, odd_h);
    for y in 0..odd_h {
        for x in 0..odd_w {
            src_roi.set_pixel(x, y, [40, 110, 210]);
            dst_roi.set_pixel(x, y, [200, 90, 50]);
            let dx = x as f32 - 86.0;
            let dy = y as f32 - 98.0;
            alpha_roi.data[y * odd_w + x] = (1.0 - (dx * dx + dy * dy).sqrt() / 70.0).clamp(0.0, 1.0);
        }
    }
    let blended = laplacian_pyramid_blend(&src_roi, &dst_roi, &alpha_roi, 5);
    assert_eq!((blended.width, blended.height), (odd_w, odd_h));
    // Center pixel should be close to src_roi [40,110,210], corner close to dst_roi [200,90,50]
    let center = blended.pixel(86, 98);
    let corner = blended.pixel(0, 0);
    assert!(center[2] > center[0], "center should favor src R>B: {center:?}");
    assert!(corner[0] > corner[2], "corner should favor dst B>R: {corner:?}");

    // 3. Continuous [0, 255] f32 L*a*b* roundtrip & zero u8 banding
    let white_lab = bgr_pixel_to_lab_f32(255.0, 255.0, 255.0);
    assert!((white_lab[0] - 255.0).abs() < 0.05);
    assert!((white_lab[1] - 128.0).abs() < 0.05);
    assert!((white_lab[2] - 128.0).abs() < 0.05);

    let black_lab = bgr_pixel_to_lab_f32(0.0, 0.0, 0.0);
    assert!(black_lab[0].abs() < 0.05);
    assert!((black_lab[1] - 128.0).abs() < 0.05);
    assert!((black_lab[2] - 128.0).abs() < 0.05);

    // Check smooth continuous gradient in f32 Lab (no u8 step quantization)
    let l1 = bgr_pixel_to_lab_f32(100.0, 120.0, 140.0);
    let l2 = bgr_pixel_to_lab_f32(100.25, 120.25, 140.25);
    assert!(l2[0] > l1[0] && (l2[0] - l1[0]) < 0.5, "f32 Lab lost sub-LSB precision");
    let back = lab_f32_to_bgr_f32(l2[0], l2[1], l2[2]);
    assert!((back[0] - 100.25).abs() < 0.05);
    assert!((back[1] - 120.25).abs() < 0.05);
    assert!((back[2] - 140.25).abs() < 0.05);

    let grad_img = ImageBgr::filled(32, 32, [95, 130, 175]);
    let lab_img = bgr_to_lab_f32(&grad_img);
    let roundtrip = lab_f32_to_bgr(&lab_img);
    assert_eq!(roundtrip.pixel(16, 16), [95, 130, 175]);

    // Color transfer SpatialLab & grain & beauty smoke test
    let ct = apply_color_transfer(
        &src_roi,
        &dst_roi,
        &alpha_roi,
        ColorTransferMode::SpatialLab,
        Some(&alpha_roi),
        None,
        None,
        0.72,
    );
    assert_eq!((ct.width, ct.height), (odd_w, odd_h));
    let grained = transfer_scene_skin_grain(&ct, &dst_roi, Some(&alpha_roi), 0.55, true);
    assert_eq!((grained.width, grained.height), (odd_w, odd_h));

    // 4. Foreground border color extrapolation
    let mut border_img = ImageBgr::filled(64, 64, [0, 0, 0]); // dark backdrop at mask==0
    let mut fg_mask = MaskF32::zeros(64, 64);
    for y in 16..48 {
        for x in 16..48 {
            border_img.set_pixel(x, y, [110, 150, 210]);
            fg_mask.data[y * 64 + x] = 1.0;
        }
    }
    let extrap = extrapolate_border_colors(&border_img, &fg_mask, 0.5, 17);
    let outside_near_edge = extrap.pixel(13, 32);
    assert!(
        outside_near_edge[2] > 100 && outside_near_edge[0] > 50,
        "Expected extrapolated skin tone outside border, got {outside_near_edge:?}"
    );

    // 5. Beauty postprocess smoke test
    let mut beauty_img = ImageBgr::filled(64, 64, [120, 140, 170]);
    let bp = BeautyParams {
        smooth: 0.4,
        brighten: 0.15,
        sharpness: 0.3,
        ..Default::default()
    };
    apply_beauty_postprocess(&mut beauty_img, &bp, &[[8.0, 8.0, 56.0, 56.0]], &[]);
    assert!(beauty_img.pixel(32, 32)[2] >= 170);

    // 6. Distance-based feathering
    let feathered = feather_mask_distance(&fg_mask, 6.0);
    assert_eq!(feathered.data[0], 0.0);
    assert!((feathered.data[32 * 64 + 32] - 1.0).abs() < 1e-4);
    let edge_val = feathered.data[18 * 64 + 32];
    assert!(edge_val > 0.05 && edge_val < 0.95, "Expected smooth edge ramp, got {edge_val}");
}

#[test]
fn test_cube_lut_parse_scan_and_apply() {
    let cfg = repo_config();
    let cache = LutCache::new();
    let items = cache.scan_luts(&cfg.luts_dir);
    assert!(items.len() >= 4, "Expected >= 4 .cube LUTs in models/luts");

    let teal_path = cfg.luts_dir.join("teal_orange.cube");
    let lut = cache.get(&teal_path).unwrap();
    assert_eq!(lut.size, 17);

    let mut frame = ImageBgr::filled(64, 64, [100, 130, 180]);
    let orig = frame.clone();
    lut.apply_bgr_fast(&mut frame, 1.0);
    assert_ne!(frame.data, orig.data);

    let mut frame2 = orig.clone();
    lut.apply_bgr_trilinear(&mut frame2, 1.0);
    assert_ne!(frame2.data, orig.data);

    // 64^3 identity LUT check
    let size = 64usize;
    let mut raw = format!("TITLE \"Identity64\"\nLUT_3D_SIZE {size}\n");
    for b in 0..size {
        let bv = b as f32 / (size - 1) as f32;
        for g in 0..size {
            let gv = g as f32 / (size - 1) as f32;
            for r in 0..size {
                let rv = r as f32 / (size - 1) as f32;
                raw.push_str(&format!("{rv:.6} {gv:.6} {bv:.6}\n"));
            }
        }
    }
    let id64 = CubeLut::parse_str(&raw, "id64".into(), "id64.cube".into(), raw.len() as u64).unwrap();
    assert_eq!(id64.size, 64);
    let mut id_frame = orig.clone();
    id64.apply_bgr_trilinear(&mut id_frame, 1.0);
    assert_eq!(id_frame.pixel(10, 10), orig.pixel(10, 10));
}

#[test]
fn test_real_gpu_vram_manager_cuda_ep_and_runtime_dtype() {
    let cfg = repo_config();
    let profile = ProfileConfig::for_profile(ProfileName::Balanced);
    let telemetry = TelemetryService::new(&cfg);
    let eff_cap = telemetry.effective_vram_mb(profile.vram_cap_mb);
    assert!(eff_cap <= 3072, "Balanced effective cap must be <= 3072 MiB, got {eff_cap}");

    let baseline_nvml = get_vram_used_mb(0);
    let registry = Arc::new(ModelRegistry::new(cfg.clone()).unwrap());
    let vram = VramManager::new(cfg, registry, profile);

    let (scrfd, _) = vram
        .load_model("scrfd_2.5g_fp16", false, false, None)
        .expect("Failed to load scrfd_2.5g.fp16.onnx");
    let (bisenet, _) = vram
        .load_model("bisenet_resnet_34_fp16", false, false, None)
        .expect("Failed to load bisenet_resnet_34.fp16.onnx");

    assert_eq!(
        scrfd.active_provider, "CUDAExecutionProvider",
        "Expected CUDAExecutionProvider for scrfd_2.5g_fp16, got {}",
        scrfd.active_provider
    );
    assert_eq!(
        bisenet.active_provider, "CUDAExecutionProvider",
        "Expected CUDAExecutionProvider for bisenet_resnet_34_fp16, got {}",
        bisenet.active_provider
    );

    // Verify runtime I/O dtype inspection detects Float32 (even though manifest/variant precision says "fp16")
    assert_eq!(
        scrfd.primary_input().unwrap().elem_type,
        TensorElementType::Float32,
        "scrfd_2.5g.fp16.onnx keeps f32 I/O"
    );
    assert_eq!(
        bisenet.primary_input().unwrap().elem_type,
        TensorElementType::Float32,
        "bisenet_resnet_34.fp16.onnx keeps f32 I/O"
    );

    // Execute a real forward pass on CUDA EP to confirm CUDA 12 / cuDNN 9 DLLs work cleanly
    {
        let mut sess = scrfd.session.lock().unwrap();
        let dummy = ndarray::Array4::<f32>::zeros((1, 3, 640, 640));
        let input_val = Tensor::from_array(dummy).unwrap();
        let outputs = sess.run(ort::inputs![input_val]).unwrap();
        assert!(outputs.len() >= 3);
    }
    {
        let mut sess = bisenet.session.lock().unwrap();
        let dummy = ndarray::Array4::<f32>::zeros((1, 3, 512, 512));
        let input_val = Tensor::from_array(dummy).unwrap();
        let outputs = sess.run(ort::inputs![input_val]).unwrap();
        assert!(outputs.len() >= 1);
    }

    let nvml_vram = get_vram_used_mb(0);
    let delta_nvml = (nvml_vram - baseline_nvml).max(0.0);
    let model_vram = vram.tracked_model_vram_mb();
    let mgr_vram = vram.current_vram_used_mb();
    println!(
        "GPU Telemetry: SCRFD provider={}, BiSeNet provider={}, NVML VRAM={:.1} MiB (baseline={:.1}, delta={:.1}), VramManager model={:.1} MiB / tracked={:.1} MiB",
        scrfd.active_provider, bisenet.active_provider, nvml_vram, baseline_nvml, delta_nvml, model_vram, mgr_vram
    );
    assert!(
        delta_nvml <= 3072.0,
        "Test CUDA VRAM delta ({delta_nvml:.1} MiB; total={nvml_vram:.1}, baseline={baseline_nvml:.1}) exceeded Balanced 3072 MiB cap!"
    );
    assert!(
        model_vram <= 3072.0,
        "VramManager model VRAM ({model_vram:.1} MiB) exceeded Balanced 3072 MiB cap!"
    );

    // Verify TelemetryService HardwareReport populates CPU, RAM & GPU
    let report = telemetry.hardware_report(
        &vram.profile(),
        swapface_core::HardwareCapabilities {
            cuda_ep: true,
            ..Default::default()
        },
    );
    assert!(report.cpu.logical_processors >= 1);
    assert!(report.ram.total_mb > 1024.0);
    if let Some(gpu) = &report.gpu {
        assert!(gpu.vram_budget_mb <= 3072);
    }

    vram.unload_all();
}
