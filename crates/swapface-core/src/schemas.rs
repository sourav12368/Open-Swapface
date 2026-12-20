use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Role of an ONNX model in the face swap / portrait pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    Detector,
    Recognizer,
    Swapper,
    Restorer,
    Occlusion,
    Parser,
    Landmarker,
    PortraitFeature,
    PortraitMotion,
    PortraitGenerator,
    PortraitStitcher,
    PortraitEye,
    PortraitLip,
}

impl ModelRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Detector => "detector",
            Self::Recognizer => "recognizer",
            Self::Swapper => "swapper",
            Self::Restorer => "restorer",
            Self::Occlusion => "occlusion",
            Self::Parser => "parser",
            Self::Landmarker => "landmarker",
            Self::PortraitFeature => "portrait_feature",
            Self::PortraitMotion => "portrait_motion",
            Self::PortraitGenerator => "portrait_generator",
            Self::PortraitStitcher => "portrait_stitcher",
            Self::PortraitEye => "portrait_eye",
            Self::PortraitLip => "portrait_lip",
        }
    }
}

/// Execution hardware / thermal profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileName {
    Eco,
    #[default]
    Balanced,
    Turbo,
}

impl ProfileName {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Eco => "eco",
            Self::Balanced => "balanced",
            Self::Turbo => "turbo",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "eco" => Self::Eco,
            "turbo" => Self::Turbo,
            _ => Self::Balanced,
        }
    }
}

/// Which detected target faces to swap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetFaceMode {
    #[default]
    Largest,
    All,
    Index,
}

/// Masking strategy for compositing swapped faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    Auto,
    Ellipse,
    Xseg,
    Bisenet,
    #[default]
    Fused,
}

/// Blending method for ROI compositing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Laplacian,
    Alpha,
}

/// Skin tone and lighting transfer mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorTransferMode {
    Lab,
    Rct,
    #[default]
    SpatialLab,
    None,
}

/// Face swap pipeline mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwapMode {
    PortraitMimic,
    #[default]
    FullSwap,
    Natural,
}

/// Kind of processing job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    Image,
    Batch,
    Video,
}

/// Job execution state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Canonical face-swap, masking, restoration, and beauty controls with hyperreal defaults (`SPEC.md` §6).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SwapParams {
    pub target_face_mode: TargetFaceMode,
    pub target_face_index: usize,
    pub similarity_threshold: f32,
    pub swap_strength: f32,
    pub mask_feather: f32,
    pub mouth_preserve: f32,
    pub restoration_enabled: bool,
    pub restoration_strength: f32,
    pub beauty_smooth: f32,
    pub beauty_brighten: f32,
    pub color_match: bool,
    pub lut_id: Option<String>,
    pub lut_intensity: f32,

    // v2 realism, tracking, occlusion, and beauty extensions
    pub swapper_model_id: Option<String>,
    pub occlusion_enabled: bool,
    pub mask_mode: MaskMode,
    pub eyebrow_preserve: f32,
    pub blend_mode: BlendMode,
    pub color_transfer_mode: ColorTransferMode,
    pub restorer_detail_boost: f32,
    pub face_detection_threshold: f32,
    pub face_tracking_smoothing: f32,
    pub hold_lost_face: bool,
    pub beauty_thin_face: f32,
    pub beauty_big_eye: f32,
    pub beauty_whiten: f32,
    pub beauty_lip_tint: f32,
    pub beauty_lip_color: String,
    pub beauty_blusher: f32,
    pub beauty_sharpness: f32,

    // v0.3/v0.4 hyper-realism modes
    pub swap_mode: SwapMode,
    pub include_hair: bool,
    pub hair_blend_strength: f32,
    pub face_structure_strength: f32,
    pub expression_mimic_strength: f32,
    pub portrait_head_follow: f32,
    pub look_filter: Option<String>,
}

impl Default for SwapParams {
    fn default() -> Self {
        Self {
            target_face_mode: TargetFaceMode::Largest,
            target_face_index: 0,
            similarity_threshold: 0.6,
            swap_strength: 1.0,
            mask_feather: 0.18,
            mouth_preserve: 0.0,
            restoration_enabled: true,
            restoration_strength: 0.52,
            beauty_smooth: 0.0,
            beauty_brighten: 0.0,
            color_match: true,
            lut_id: None,
            lut_intensity: 0.75,

            swapper_model_id: None,
            occlusion_enabled: true,
            mask_mode: MaskMode::Fused,
            eyebrow_preserve: 0.0,
            blend_mode: BlendMode::Laplacian,
            color_transfer_mode: ColorTransferMode::SpatialLab,
            restorer_detail_boost: 0.55,
            face_detection_threshold: 0.42,
            face_tracking_smoothing: 0.72,
            hold_lost_face: true,
            beauty_thin_face: 0.0,
            beauty_big_eye: 0.0,
            beauty_whiten: 0.0,
            beauty_lip_tint: 0.0,
            beauty_lip_color: "#c84b61".to_string(),
            beauty_blusher: 0.0,
            beauty_sharpness: 0.0,

            swap_mode: SwapMode::FullSwap,
            include_hair: true,
            hair_blend_strength: 0.92,
            face_structure_strength: 0.35,
            expression_mimic_strength: 0.90,
            portrait_head_follow: 0.80,
            look_filter: None,
        }
    }
}

/// Per-target-face mapping binding a detected face slot to a source portrait (`None` = skip).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceMappingSlot {
    pub target_face_index: usize,
    #[serde(default)]
    pub target_embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub source_face_index: usize,
}

/// Context passed into `SwapEngine::process_frame`.
#[derive(Clone, Debug)]
pub struct FrameProcessContext<'a> {
    pub source_id: Option<&'a str>,
    pub source_face_index: usize,
    pub params: &'a SwapParams,
    pub face_mappings: &'a [FaceMappingSlot],
    pub use_temporal: bool,
    pub live_fast: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetectedFaceSummary {
    pub index: usize,
    pub bbox: [f32; 4],
    pub score: f32,
    #[serde(default)]
    pub thumbnail_b64: String,
    #[serde(default)]
    pub thumbnail_rgb: Vec<u8>,
    #[serde(default)]
    pub thumbnail_w: u32,
    #[serde(default)]
    pub thumbnail_h: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceAnalyzeResult {
    pub source_id: String,
    pub faces: Vec<DetectedFaceSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetFaceSummary {
    pub index: usize,
    pub bbox: [f32; 4],
    pub score: f32,
    #[serde(default)]
    pub thumbnail_b64: String,
    #[serde(default)]
    pub thumbnail_rgb: Vec<u8>,
    #[serde(default)]
    pub thumbnail_w: u32,
    #[serde(default)]
    pub thumbnail_h: u32,
    #[serde(default)]
    pub embedding_norm: f32,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetAnalyzeResult {
    pub width: u32,
    pub height: u32,
    pub faces: Vec<TargetFaceSummary>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FrameProcessStats {
    pub faces_detected: usize,
    pub faces_swapped: usize,
    pub elapsed_ms: f64,
    pub vram_used_mb: f32,
    pub scene_cut: bool,
    /// Time spent in each stage of this frame, for benchmarks and the live stats overlay.
    #[serde(default)]
    pub stages: StageTimings,
}

/// Per-stage wall time of one `process_frame` call, in milliseconds. Stages that didn't run are 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StageTimings {
    /// Face detection (or 0 on frames that reuse tracked boxes).
    pub detect_ms: f64,
    /// Source↔target identity matching.
    pub assign_ms: f64,
    /// 68-point landmarks.
    pub landmarks_ms: f64,
    /// BiSeNet face parsing.
    pub parse_ms: f64,
    /// Face-swapper inference.
    pub swap_ms: f64,
    /// Masks, colour match, restorer and paste-back.
    pub composite_ms: f64,
    /// Hair and ear transfer.
    pub hair_ms: f64,
    /// Beauty filters and LUT grading.
    pub post_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettingsPayload {
    pub output_dir: String,
    pub face_detection_threshold: f32,
    pub face_tracking_smoothing: f32,
    pub restorer_detail_boost: f32,
    pub color_transfer_mode: ColorTransferMode,
    pub hold_lost_face: bool,
    pub nvenc_hq: bool,
    pub live_preview: bool,
    pub auto_rotate: bool,
    pub prefer_fp16: bool,
}

impl Default for AppSettingsPayload {
    fn default() -> Self {
        Self {
            output_dir: "outputs".to_string(),
            face_detection_threshold: 0.42,
            face_tracking_smoothing: 0.72,
            restorer_detail_boost: 0.55,
            color_transfer_mode: ColorTransferMode::SpatialLab,
            hold_lost_face: true,
            nvenc_hq: true,
            live_preview: true,
            auto_rotate: false,
            prefer_fp16: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GalleryItem {
    pub id: String,
    pub kind: JobKind,
    pub output_path: String,
    pub created_at: String,
    #[serde(default)]
    pub thumbnail_b64: Option<String>,
    #[serde(default)]
    pub faces_swapped: Option<u64>,
    #[serde(default)]
    pub elapsed_ms: Option<f64>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub source_label: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuTelemetry {
    pub name: String,
    pub physical_cores: usize,
    pub logical_processors: usize,
    pub usage_pct: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RamTelemetry {
    pub total_mb: f32,
    pub available_mb: f32,
    pub used_pct: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub name: String,
    pub driver_version: Option<String>,
    pub compute_capability: Option<String>,
    pub vram_total_mb: f32,
    pub vram_used_mb: f32,
    pub vram_free_mb: f32,
    pub vram_budget_mb: u32,
    pub gpu_util_pct: Option<f32>,
    pub temp_c: Option<f32>,
    pub power_watts: Option<f32>,
    pub power_limit_watts: Option<f32>,
    pub pstate: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub cuda_ep: bool,
    pub tensorrt_ep: bool,
    pub directml_ep: bool,
    /// Apple CoreML (GPU + Neural Engine) on macOS.
    #[serde(default)]
    pub coreml_ep: bool,
    pub ffmpeg_path: Option<String>,
    pub ffprobe_path: Option<String>,
    pub nvenc_h264: bool,
    pub nvdec_h264: bool,
    pub virtual_cam_backends: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareReport {
    pub cpu: CpuTelemetry,
    pub ram: RamTelemetry,
    pub gpu: Option<GpuTelemetry>,
    pub capabilities: HardwareCapabilities,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelItem {
    pub id: String,
    pub role: ModelRole,
    pub name: String,
    pub filename: String,
    pub sha256_expected: Option<String>,
    pub sha256_actual: Option<String>,
    pub verified: bool,
    pub present: bool,
    pub loaded: bool,
    pub size_mb: f64,
    pub est_vram_mb: u32,
    pub precision: String,
    pub license_notice: String,
    pub signature_valid: Option<bool>,
    pub validation_error: Option<String>,
    pub preprocess: BTreeMap<String, serde_json::Value>,
    pub can_optimize_fp16: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LutItem {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub size: usize,
    pub file_size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoSwapOptions {
    pub use_hw_decode: bool,
    pub use_hw_encode: bool,
    pub codec: String,
    pub cq_or_crf: u32,
    pub preset: String,
    pub keep_audio: bool,
    pub fps_limit: Option<f64>,
    pub trim_start_s: Option<f64>,
    pub trim_end_s: Option<f64>,
    pub nvenc_hq: bool,
    pub upscale_2x: bool,
    pub live_preview: bool,
    pub auto_rotate: bool,
}

impl Default for VideoSwapOptions {
    fn default() -> Self {
        Self {
            use_hw_decode: true,
            use_hw_encode: true,
            codec: "h264_nvenc".to_string(),
            cq_or_crf: 21,
            preset: "p4".to_string(),
            keep_audio: true,
            fps_limit: None,
            trim_start_s: None,
            trim_end_s: None,
            nvenc_hq: true,
            upscale_2x: false,
            live_preview: true,
            auto_rotate: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BenchmarkStats {
    pub mode: String,
    pub fixture: String,
    pub cold_load_ms: f64,
    pub wall_ms: f64,
    pub steady_fps: f64,
    pub mean_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub peak_vram_mb: f32,
    pub decoded_frames: u64,
    pub output_frames: u64,
    pub output_duration_s: f64,
    pub has_audio: bool,
}
