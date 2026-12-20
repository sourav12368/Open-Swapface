pub mod config;
pub mod detector;
pub mod engine;
pub mod error;
pub mod imgproc;
pub mod landmarker;
pub mod live_portrait;
pub mod lut;
pub mod masker;
pub mod onnx_pb;
pub mod profiling;
pub mod recognizer;
pub mod registry;
pub mod restorer;
pub mod schemas;
pub mod storage;
pub mod swapper;
pub mod telemetry;
pub mod tracker;
pub mod vram;

#[doc(hidden)]
pub fn workspace_stub_ready() -> bool {
    true
}

pub use config::{
    init_rayon_pool, resolve_repo_root, AppConfig, CudnnAlgoSearch, ProfileConfig, APP_VERSION,
    HARD_VRAM_CAP_MB, NVDEC_VRAM_HEADROOM_MB, SOFT_VRAM_TARGET_MB, VRAM_SAFETY_HEADROOM_MB,
};
pub use detector::{bbox_iou, estimate_kps_from_bbox, DetectOptions, DetectedFace, FaceDetector};
pub use engine::SwapEngine;
pub use error::{Result, SwapError};
pub use landmarker::{
    estimate_68_from_5, sanitize_landmarks_68, FaceLandmarker, LandmarkTemporalSmoother,
};
pub use live_portrait::{
    blend_rotation_delta, compute_eye_ratios_68, compute_lip_ratio_68, create_rotation,
    limit_angle, limit_expression, rotation_to_euler_xyz, LivePortraitEngine, MotionResult,
};
pub use masker::{
    build_elliptical_mask, build_eyebrow_preserve_mask, build_mouth_preserve_mask,
    project_xseg_to_ffhq_occlusion, verify_hyperswap_mask, BisenetRegions, FaceMasker,
};
pub use recognizer::{
    aggregate_embeddings, compute_face_quality, cosine_similarity, l2_normalize,
    match_mapping_slot_to_face, select_target_faces, FaceIdentityMatcher, FaceRecognizer,
};
pub use restorer::FaceRestorer;
pub use swapper::{compute_structure_warp_map, pose_delta_degrees_68, FaceSwapper};
pub use tracker::{FaceTracker, OneEuroFilterVec, SceneCutDetector};
pub use imgproc::{
    align_face, apply_beauty_postprocess, apply_color_transfer, apply_high_pass_detail_boost,
    bgr_pixel_to_lab_f32, bgr_to_lab_f32, box_blur_f32, dilate_mask, draw_filled_ellipse,
    erode_mask, estimate_affine_2d, estimate_face_pose_5pt, extrapolate_border_colors,
    feather_mask_distance, fill_poly_mask, gaussian_blur_f32, gaussian_blur_mask,
    get_reference_landmarks,
    kps_are_geometrically_valid, lab_f32_to_bgr, lab_f32_to_bgr_f32, laplacian_pyramid_blend,
    morph_close_mask, pyr_down_f32, pyr_up_f32, remap_bgr, remap_f32, remap_f32_mask, resize_bgr,
    resize_f32, resize_mask, roi_warp_and_blend, rotation_matrix_2d, sobel_grad2_f32,
    transfer_scene_skin_grain, warp_affine_bgr, warp_affine_f32, warp_affine_mask,
    weighted_umeyama_2d, Affine2x3, AlignTemplate, BeautyParams, BorderMode, ImageBgr, ImageF32,
    Interpolation, MaskF32, ScratchBuffers, ARCFACE_512_TEMPLATE, ARCFACE_DST_112,
    FFHQ_512_TEMPLATE,
};
pub use lut::{CubeLut, LutCache};
pub use onnx_pb::{
    extract_emap_from_bytes, extract_emap_from_file, extract_initializer_f32, inspect_onnx_bytes,
    inspect_onnx_file, OnnxDim, OnnxInitializerMeta, OnnxModelSummary, OnnxValueInfo,
};
pub use registry::{compute_sha256, ModelRegistry, RegisteredModel};
pub use schemas::{
    AppSettingsPayload, BenchmarkStats, BlendMode, ColorTransferMode, CpuTelemetry,
    DetectedFaceSummary, FaceMappingSlot, FrameProcessContext, FrameProcessStats, GalleryItem,
    GpuTelemetry, HardwareCapabilities, HardwareReport, JobKind, JobState, LutItem, MaskMode,
    ModelItem, ModelRole, ProfileName, RamTelemetry, SourceAnalyzeResult, StageTimings, SwapMode,
    SwapParams,
    TargetAnalyzeResult, TargetFaceMode, TargetFaceSummary, VideoSwapOptions,
};
pub use storage::{
    is_untouched_legacy_defaults, write_atomic, GalleryStore, SettingsStore, SourceFaceRecord,
    SourcePortraitRecord, SourceVault,
};
pub use telemetry::{
    collect_gpu_telemetry, get_vram_total_mb, get_vram_used_mb, TelemetryService,
};
pub use vram::{
    ensure_ort_initialized, prepare_runtime_dlls, LoadedSession, TensorPortMeta, VramManager,
    EVICTION_PRIORITY,
};
