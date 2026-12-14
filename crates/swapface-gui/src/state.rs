use std::collections::HashMap;
use std::path::PathBuf;

use swapface_core::{
    AppSettingsPayload, FaceMappingSlot, GalleryItem, HardwareReport, LutItem, ModelItem,
    ProfileConfig, ProfileName, SourceAnalyzeResult, TargetAnalyzeResult,
    VideoSwapOptions,
};
use swapface_video::{
    CameraInfoSummary, GifToMp4Result, JobStage, VideoInfo, VideoJobHandle, VideoJobStats,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkspaceTab {
    Video,
    Photo,
    LiveCamera,
    Saved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhotoSubTab {
    Single,
    Batch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareView {
    Split,
    SideBySide,
    ResultOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GalleryFilter {
    All,
    Image,
    Video,
    Batch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    FaceLook,
    Performance,
    Tracking,
    Models,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotAssignment {
    Default,
    Skip,
    Source {
        // index into source_vault
        vault_idx: usize,
    },
}

pub struct SourceVaultEntry {
    pub source_id: String,
    pub label: String,
    pub faces: Vec<SourceFaceUi>,
    pub selected_face_index: usize,
}

pub struct SourceFaceUi {
    pub index: usize,
    pub thumb_tex: Option<egui::TextureHandle>,
}

pub struct TargetFaceUi {
    pub index: usize,
    pub embedding: Option<Vec<f32>>,
    pub thumb_tex: Option<egui::TextureHandle>,
}

#[derive(Clone, Debug)]
pub struct VideoJobUiState {
    pub stage: JobStage,
    pub progress_pct: f32,
    pub processed_frames: u64,
    pub total_frames: u64,
    pub fps: f64,
    pub status_message: String,
    pub output_path: Option<PathBuf>,
    pub stats: Option<VideoJobStats>,
    pub error: Option<String>,
    pub shell_open_notice: Option<String>,
}

impl Default for VideoJobUiState {
    fn default() -> Self {
        Self {
            stage: JobStage::Queued,
            progress_pct: 0.0,
            processed_frames: 0,
            total_frames: 0,
            fps: 0.0,
            status_message: String::new(),
            output_path: None,
            stats: None,
            error: None,
            shell_open_notice: None,
        }
    }
}

pub struct VideoTabState {
    pub input_path: String,
    pub output_path: String,
    pub last_auto_output: String,
    pub probe_info: Option<VideoInfo>,
    pub probing: bool,
    pub seek_time_s: f64,
    pub seek_pending: bool,
    pub seek_preview_tex: Option<egui::TextureHandle>,
    pub live_preview_tex: Option<egui::TextureHandle>,
    pub target_faces: Vec<TargetFaceUi>,
    pub slot_assignments: HashMap<usize, SlotAssignment>,
    pub options: VideoSwapOptions,
    pub export_options_open: bool,
    pub fps_limit_text: String,
    pub active_job: Option<VideoJobUiState>,
    pub active_handle: Option<VideoJobHandle>,
    pub error: Option<String>,
}

impl Default for VideoTabState {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            last_auto_output: String::new(),
            probe_info: None,
            probing: false,
            seek_time_s: 0.0,
            seek_pending: false,
            seek_preview_tex: None,
            live_preview_tex: None,
            target_faces: Vec::new(),
            slot_assignments: HashMap::new(),
            options: VideoSwapOptions::default(),
            export_options_open: false,
            fps_limit_text: String::new(),
            active_job: None,
            active_handle: None,
            error: None,
        }
    }
}

pub struct PhotoTabState {
    pub sub_tab: PhotoSubTab,
    pub target_path: String,
    pub output_path: String,
    pub before_tex: Option<egui::TextureHandle>,
    pub after_tex: Option<egui::TextureHandle>,
    pub analyzing_target: bool,
    pub target_faces: Vec<TargetFaceUi>,
    pub slot_assignments: HashMap<usize, SlotAssignment>,
    pub swapping: bool,
    pub compare_view: CompareView,
    pub split_ratio: f32,
    pub last_faces_swapped: Option<usize>,
    pub last_elapsed_ms: Option<f64>,
    pub saved_output_path: Option<PathBuf>,
    pub error: Option<String>,
    pub shell_open_notice: Option<String>,

    // Batch folder mode
    pub batch_input_dir: String,
    pub batch_output_dir: String,
    pub batch_job: Option<VideoJobUiState>,
    pub batch_handle: Option<VideoJobHandle>,
    pub batch_error: Option<String>,
}

impl Default for PhotoTabState {
    fn default() -> Self {
        Self {
            sub_tab: PhotoSubTab::Single,
            target_path: String::new(),
            output_path: String::new(),
            before_tex: None,
            after_tex: None,
            analyzing_target: false,
            target_faces: Vec::new(),
            slot_assignments: HashMap::new(),
            swapping: false,
            compare_view: CompareView::Split,
            split_ratio: 0.5,
            last_faces_swapped: None,
            last_elapsed_ms: None,
            saved_output_path: None,
            error: None,
            shell_open_notice: None,
            batch_input_dir: String::new(),
            batch_output_dir: String::new(),
            batch_job: None,
            batch_handle: None,
            batch_error: None,
        }
    }
}

pub struct LiveTabState {
    pub cameras: Vec<CameraInfoSummary>,
    pub selected_camera_idx: u32,
    pub resolution_idx: usize,
    pub mirror: bool,
    pub paused: bool,
    pub virtual_cam_backends: Vec<String>,
    pub vcam_help_open: bool,
    pub running: bool,
    pub preview_tex: Option<egui::TextureHandle>,
    pub fps: f64,
    pub latency_ms: f64,
    pub vram_used_mb: f32,
    pub faces_detected: usize,
    pub faces_swapped: usize,
    pub error: Option<String>,
}

impl Default for LiveTabState {
    fn default() -> Self {
        Self {
            cameras: Vec::new(),
            selected_camera_idx: 0,
            resolution_idx: 1, // 720p
            mirror: true,
            paused: false,
            virtual_cam_backends: Vec::new(),
            vcam_help_open: false,
            running: false,
            preview_tex: None,
            fps: 0.0,
            latency_ms: 0.0,
            vram_used_mb: 0.0,
            faces_detected: 0,
            faces_swapped: 0,
            error: None,
        }
    }
}

pub struct SavedTabState {
    pub items: Vec<GalleryItem>,
    pub thumbs: HashMap<String, egui::TextureHandle>,
    pub filter: GalleryFilter,
    pub refreshing: bool,
    pub error: Option<String>,
    pub shell_open_notice: Option<String>,
}

impl Default for SavedTabState {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            thumbs: HashMap::new(),
            filter: GalleryFilter::All,
            refreshing: false,
            error: None,
            shell_open_notice: None,
        }
    }
}

pub struct SettingsModalState {
    pub open: bool,
    pub tab: SettingsTab,
    pub draft: AppSettingsPayload,
    pub saving: bool,
    pub saved_notice: bool,
    pub error: Option<String>,
    pub gif_input_path: String,
    pub gif_converting: bool,
    pub gif_result: Option<GifToMp4Result>,
    pub gif_error: Option<String>,
    pub tech_details_open: bool,
}

impl Default for SettingsModalState {
    fn default() -> Self {
        Self {
            open: false,
            tab: SettingsTab::General,
            draft: AppSettingsPayload::default(),
            saving: false,
            saved_notice: false,
            error: None,
            gif_input_path: String::new(),
            gif_converting: false,
            gif_result: None,
            gif_error: None,
            tech_details_open: false,
        }
    }
}

pub fn build_face_mappings(
    target_faces: &[TargetFaceUi],
    assignments: &HashMap<usize, SlotAssignment>,
    vault: &[SourceVaultEntry],
    default_source_id: Option<&str>,
    default_source_face_index: usize,
) -> Vec<FaceMappingSlot> {
    if target_faces.is_empty() {
        return Vec::new();
    }
    let customized = target_faces.iter().any(|f| {
        !matches!(
            assignments.get(&f.index).copied().unwrap_or(SlotAssignment::Default),
            SlotAssignment::Default
        )
    });
    if !customized {
        return Vec::new();
    }

    target_faces
        .iter()
        .map(|f| {
            let assign = assignments
                .get(&f.index)
                .copied()
                .unwrap_or(SlotAssignment::Default);
            match assign {
                SlotAssignment::Skip => FaceMappingSlot {
                    target_face_index: f.index,
                    target_embedding: f.embedding.clone(),
                    source_id: None,
                    source_face_index: 0,
                },
                SlotAssignment::Source { vault_idx } => {
                    if let Some(entry) = vault.get(vault_idx) {
                        FaceMappingSlot {
                            target_face_index: f.index,
                            target_embedding: f.embedding.clone(),
                            source_id: Some(entry.source_id.clone()),
                            source_face_index: entry.selected_face_index,
                        }
                    } else {
                        FaceMappingSlot {
                            target_face_index: f.index,
                            target_embedding: f.embedding.clone(),
                            source_id: default_source_id.map(str::to_string),
                            source_face_index: default_source_face_index,
                        }
                    }
                }
                SlotAssignment::Default => FaceMappingSlot {
                    target_face_index: f.index,
                    target_embedding: f.embedding.clone(),
                    source_id: default_source_id.map(str::to_string),
                    source_face_index: default_source_face_index,
                },
            }
        })
        .collect()
}

pub struct BackendSnapshot {
    pub ready: bool,
    pub init_error: Option<String>,
    pub active_profile: ProfileName,
    pub profile_config: ProfileConfig,
    pub settings: AppSettingsPayload,
    pub models: Vec<ModelItem>,
    pub luts: Vec<LutItem>,
    pub hardware: Option<HardwareReport>,
}

impl Default for BackendSnapshot {
    fn default() -> Self {
        Self {
            ready: false,
            init_error: None,
            active_profile: ProfileName::Balanced,
            profile_config: ProfileConfig::for_profile(ProfileName::Balanced),
            settings: AppSettingsPayload::default(),
            models: Vec::new(),
            luts: Vec::new(),
            hardware: None,
        }
    }
}

pub struct SourceAnalysisPayload {
    pub label: String,
    pub result: SourceAnalyzeResult,
}

pub struct TargetAnalysisPayload {
    pub target_res: TargetAnalyzeResult,
    pub preview_rgb: Vec<u8>,
    pub preview_w: u32,
    pub preview_h: u32,
}
