pub mod gif;
pub mod image_pipeline;
pub mod jobs;
pub mod live_pipeline;
pub mod mux;
pub mod probe;
pub mod video_pipeline;

pub use crossbeam_channel;
pub use gif::{convert_gif_webp_to_mp4, GifToMp4Result};
pub use image_pipeline::{
    load_image_bgr, save_image_bgr_atomic, start_batch_job, swap_single_image, ImageSwapRequest,
    ImageSwapResult,
};
pub use jobs::{
    BatchSwapRequest, JobEvent, JobStage, VideoJobHandle, VideoJobStats, VideoSwapRequest,
};
pub use live_pipeline::{
    list_cameras, start_live_session, CameraInfoSummary, LiveFrame, LiveSessionConfig,
    LiveSessionHandle, LiveStats,
};
pub use mux::{
    build_encode_args, compute_trim_window, finalize_and_mux, preflight_video_encoder,
    should_apply_aac_adtstoasc, stage_temp_path_in_output_dir, EncoderChoice,
};
pub use probe::{
    is_mp4_mov_container, is_ts_container, probe_hardware_ffmpeg, probe_video_info,
    probe_virtual_cameras, VideoInfo,
};
pub use video_pipeline::{run_video_job_sync, start_video_job};

use std::sync::Arc;
use swapface_core::{
    ensure_ort_initialized, AppConfig, HardwareCapabilities, ModelRegistry, ProfileConfig,
    ProfileName, VramManager,
};

/// Collect full hardware capabilities (ORT execution providers, ffmpeg/ffprobe, NVENC/NVDEC,
/// and the read-only virtual camera probe).
pub fn collect_hardware_capabilities(config: &AppConfig) -> HardwareCapabilities {
    let mut cuda_ep = false;
    let tensorrt_ep = false;
    let mut directml_ep = false;
    let mut coreml_ep = false;

    if ensure_ort_initialized(&config.runtime_dir).is_ok() {
        if let Ok(reg) = ModelRegistry::new(config.clone()) {
            let mgr = VramManager::new(
                config.clone(),
                Arc::new(reg),
                ProfileConfig::for_profile(ProfileName::Balanced),
            );
            let ep = mgr.primary_execution_provider();
            cuda_ep = ep == "CUDAExecutionProvider";
            directml_ep = ep == "DmlExecutionProvider";
            coreml_ep = ep == "CoreMLExecutionProvider";
        }
    }

    let ffmpeg = config.find_ffmpeg();
    let ffprobe = config.find_ffprobe();
    let (nvenc_h264, nvdec_h264) = match (&ffmpeg, &ffprobe) {
        (Some(ffm), Some(ffp)) => probe_hardware_ffmpeg(ffm, ffp),
        _ => (false, false),
    };

    HardwareCapabilities {
        cuda_ep,
        tensorrt_ep,
        directml_ep,
        coreml_ep,
        ffmpeg_path: ffmpeg.map(|p| p.to_string_lossy().into_owned()),
        ffprobe_path: ffprobe.map(|p| p.to_string_lossy().into_owned()),
        nvenc_h264,
        nvdec_h264,
        virtual_cam_backends: probe_virtual_cameras(),
    }
}

#[doc(hidden)]
pub fn video_stub_ready() -> bool {
    swapface_core::workspace_stub_ready()
}
