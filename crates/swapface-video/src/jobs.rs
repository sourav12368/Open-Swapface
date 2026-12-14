use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use swapface_core::{FaceMappingSlot, SwapParams, VideoSwapOptions};

/// Coarse lifecycle stage of a background video or batch job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStage {
    Queued,
    Processing,
    Finalizing,
    Completed,
    Failed,
    Cancelled,
}

/// Detailed performance & verification statistics collected from a video swap run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VideoJobStats {
    pub wall_ms: f64,
    pub first_frame_process_ms: f64,
    pub steady_fps: f64,
    pub mean_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub process_only_mean_ms: f64,
    pub peak_vram_mb: f32,
    pub decoded_frames: u64,
    pub output_frames: u64,
    pub output_duration_s: f64,
    pub has_audio: bool,
    pub max_running_progress_pct: f32,
    pub final_progress_pct: f32,
    pub finalizing_gap_ms: f64,
    pub encoder_used: String,
    pub hw_decode_used: bool,
    pub width: u32,
    pub height: u32,
    pub faces_swapped_total: u64,
}

/// Streaming progress & completion events emitted by `start_video_job` and `start_batch_job`.
#[derive(Clone, Debug)]
pub enum JobEvent {
    Queued,
    Processing {
        progress_pct: f32,
        processed_frames: u64,
        total_frames: u64,
        fps: f64,
        preview_rgb: Option<Vec<u8>>,
        preview_w: u32,
        preview_h: u32,
    },
    Finalizing {
        progress_pct: f32,
        message: String,
    },
    Completed {
        progress_pct: f32,
        output_path: PathBuf,
        stats: VideoJobStats,
    },
    Failed {
        error: String,
    },
    Cancelled,
}

impl JobEvent {
    pub fn stage(&self) -> JobStage {
        match self {
            Self::Queued => JobStage::Queued,
            Self::Processing { .. } => JobStage::Processing,
            Self::Finalizing { .. } => JobStage::Finalizing,
            Self::Completed { .. } => JobStage::Completed,
            Self::Failed { .. } => JobStage::Failed,
            Self::Cancelled => JobStage::Cancelled,
        }
    }
}

/// Parameters for a video face-swap job.
#[derive(Clone, Debug)]
pub struct VideoSwapRequest {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub source_id: Option<String>,
    pub source_face_index: usize,
    pub swap_params: SwapParams,
    pub face_mappings: Vec<FaceMappingSlot>,
    pub video_options: VideoSwapOptions,
    pub source_label: Option<String>,
}

/// Parameters for a cancellable batch folder image-swap job.
#[derive(Clone, Debug)]
pub struct BatchSwapRequest {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub source_id: Option<String>,
    pub source_face_index: usize,
    pub swap_params: SwapParams,
    pub face_mappings: Vec<FaceMappingSlot>,
    pub source_label: Option<String>,
}

/// Handle to a running background video or batch job.
pub struct VideoJobHandle {
    cancel_flag: Arc<AtomicBool>,
    finished_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<Result<VideoJobStats>>>,
}

impl VideoJobHandle {
    pub fn new(
        cancel_flag: Arc<AtomicBool>,
        finished_flag: Arc<AtomicBool>,
        join_handle: JoinHandle<Result<VideoJobStats>>,
    ) -> Self {
        Self {
            cancel_flag,
            finished_flag,
            join_handle: Some(join_handle),
        }
    }

    /// Signal the background job to cancel cleanly.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::SeqCst)
    }

    pub fn is_finished(&self) -> bool {
        self.finished_flag.load(Ordering::SeqCst)
    }

    /// Block until the background job finishes and return its stats or error.
    pub fn wait(&mut self) -> Result<VideoJobStats> {
        let handle = self
            .join_handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("VideoJobHandle already waited"))?;
        match handle.join() {
            Ok(res) => res,
            Err(_) => anyhow::bail!("Background job thread panicked"),
        }
    }
}

impl Drop for VideoJobHandle {
    fn drop(&mut self) {
        // Do not detach silently without cancelling? Wait: callers like GUI might keep handle alive
        // while running, or drop after finished. If already finished, joining is instant.
        if self.is_finished() {
            if let Some(h) = self.join_handle.take() {
                let _ = h.join();
            }
        }
    }
}
