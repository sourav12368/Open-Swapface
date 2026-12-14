use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::schemas::ProfileName;

pub const HARD_VRAM_CAP_MB: u32 = 3276;
pub const SOFT_VRAM_TARGET_MB: u32 = 3072;
pub const VRAM_SAFETY_HEADROOM_MB: u32 = 256;
pub const NVDEC_VRAM_HEADROOM_MB: u32 = 512;
pub const APP_VERSION: &str = "0.4.0";

static RAYON_POOL_INIT: OnceLock<usize> = OnceLock::new();

/// Initialize the global `rayon` thread pool capped at `<= 8` workers (Ryzen 7 4800H Zen 2 CCX friendly).
/// Safe to call multiple times; subsequent calls return the configured worker count.
pub fn init_rayon_pool(max_workers: usize) -> usize {
    *RAYON_POOL_INIT.get_or_init(|| {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let capped = max_workers.clamp(1, 8).min(logical.max(1));
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(capped)
            .thread_name(|idx| format!("oswf-worker-{idx}"))
            .build_global();
        rayon::current_num_threads()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CudnnAlgoSearch {
    Heuristic,
    Exhaustive,
    Default,
}

/// Performance and thermal budget settings for an execution profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileConfig {
    pub name: ProfileName,
    pub label: &'static str,
    pub vram_cap_mb: u32,
    pub live_fps: u32,
    pub detect_every_n: u32,
    pub detect_every_n_cpu: u32,
    pub restorer_allowed: bool,
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub cudnn_algo: CudnnAlgoSearch,
    pub nvenc_preset: &'static str,
    pub nvenc_cq: u32,
    pub inter_frame_sleep_ms: u64,
    pub use_trt_cache: bool,
}

impl ProfileConfig {
    pub fn for_profile(profile: ProfileName) -> Self {
        match profile {
            ProfileName::Eco => Self {
                name: ProfileName::Eco,
                label: "Eco (Cool & Quiet)",
                vram_cap_mb: 2200,
                live_fps: 20,
                detect_every_n: 3,
                detect_every_n_cpu: 3,
                restorer_allowed: false,
                intra_threads: 2,
                inter_threads: 1,
                cudnn_algo: CudnnAlgoSearch::Heuristic,
                nvenc_preset: "p2",
                nvenc_cq: 23,
                inter_frame_sleep_ms: 2,
                use_trt_cache: false,
            },
            ProfileName::Balanced => Self {
                name: ProfileName::Balanced,
                label: "Balanced",
                vram_cap_mb: SOFT_VRAM_TARGET_MB,
                live_fps: 30,
                detect_every_n: 1,
                detect_every_n_cpu: 2,
                restorer_allowed: true,
                intra_threads: 4,
                inter_threads: 1,
                cudnn_algo: CudnnAlgoSearch::Heuristic,
                nvenc_preset: "p4",
                nvenc_cq: 21,
                inter_frame_sleep_ms: 0,
                use_trt_cache: false,
            },
            ProfileName::Turbo => Self {
                name: ProfileName::Turbo,
                label: "Turbo (Max FPS)",
                vram_cap_mb: HARD_VRAM_CAP_MB,
                live_fps: 60,
                detect_every_n: 1,
                detect_every_n_cpu: 1,
                restorer_allowed: true,
                intra_threads: 6,
                inter_threads: 1,
                cudnn_algo: CudnnAlgoSearch::Heuristic,
                nvenc_preset: "p1",
                nvenc_cq: 19,
                inter_frame_sleep_ms: 0,
                use_trt_cache: true,
            },
        }
    }

    pub fn effective_detect_every_n(&self, using_gpu: bool) -> u32 {
        if using_gpu {
            self.detect_every_n
        } else {
            self.detect_every_n_cpu
        }
    }
}

/// Resolved application paths and runtime configuration flags.
#[derive(Clone, Debug)]
pub struct AppConfig {
    pub repo_root: PathBuf,
    pub models_dir: PathBuf,
    pub checkpoints_dir: PathBuf,
    pub luts_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub fp16_variants_path: PathBuf,
    pub trt_cache_dir: PathBuf,
    pub outputs_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub default_profile: ProfileName,
    pub hard_vram_cap_mb: u32,
    pub allow_unverified_models: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self::load()
    }
}

impl AppConfig {
    /// Load configuration from environment overrides and repository root discovery.
    pub fn load() -> Self {
        init_rayon_pool(8);
        let repo_root = resolve_repo_root();
        Self::from_root(repo_root)
    }

    /// Build `AppConfig` rooted at `repo_root` (still honoring explicit env dir overrides).
    pub fn from_root(repo_root: PathBuf) -> Self {
        let models_dir = env_path("OPEN_SWAPFACE_MODELS_DIR")
            .unwrap_or_else(|| repo_root.join("models"));
        let checkpoints_dir = models_dir.join("checkpoints");
        let luts_dir = models_dir.join("luts");
        let manifest_path = models_dir.join("manifest.json");
        let fp16_variants_path = models_dir.join(".fp16_variants.json");
        let trt_cache_dir = models_dir.join(".trt_cache");

        let outputs_dir = env_path("OPEN_SWAPFACE_OUTPUTS_DIR")
            .unwrap_or_else(|| repo_root.join("outputs"));
        let runtime_dir = env_path("OPEN_SWAPFACE_RUNTIME_DIR")
            .unwrap_or_else(|| repo_root.join("runtime"));

        let hard_vram_cap_mb = std::env::var("OPEN_SWAPFACE_VRAM_CAP_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v.clamp(512, HARD_VRAM_CAP_MB))
            .unwrap_or(HARD_VRAM_CAP_MB);

        let default_profile = std::env::var("OPEN_SWAPFACE_PROFILE")
            .ok()
            .map(|s| ProfileName::from_str_lossy(&s))
            .unwrap_or(ProfileName::Balanced);

        let allow_unverified_models = std::env::var("OPEN_SWAPFACE_ALLOW_UNVERIFIED")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);

        Self {
            repo_root,
            models_dir,
            checkpoints_dir,
            luts_dir,
            manifest_path,
            fp16_variants_path,
            trt_cache_dir,
            outputs_dir,
            runtime_dir,
            default_profile,
            hard_vram_cap_mb,
            allow_unverified_models,
        }
    }

    /// Resolve `ffmpeg` executable path (`OPEN_SWAPFACE_FFMPEG` -> `scripts/ffmpeg/bin/ffmpeg.exe` -> `PATH`).
    pub fn find_ffmpeg(&self) -> Option<PathBuf> {
        find_tool_binary(
            "OPEN_SWAPFACE_FFMPEG",
            &self.repo_root,
            &["ffmpeg.exe", "ffmpeg"],
        )
    }

    /// Resolve `ffprobe` executable path (`OPEN_SWAPFACE_FFPROBE` -> `scripts/ffmpeg/bin/ffprobe.exe` -> `PATH`).
    pub fn find_ffprobe(&self) -> Option<PathBuf> {
        find_tool_binary(
            "OPEN_SWAPFACE_FFPROBE",
            &self.repo_root,
            &["ffprobe.exe", "ffprobe"],
        )
    }

    /// Active `ProfileConfig` for `self.default_profile`.
    pub fn active_profile_config(&self) -> ProfileConfig {
        ProfileConfig::for_profile(self.default_profile)
    }
}

/// Resolve the open-swapface repository root:
/// 1. `OPEN_SWAPFACE_ROOT` environment variable (if set and non-empty).
/// 2. Upward directory walk from `std::env::current_exe()` looking for `models/manifest.json`.
/// 3. Upward directory walk from `std::env::current_dir()` looking for `models/manifest.json`.
/// 4. Fallback to `<exe_dir>` (or `.`).
pub fn resolve_repo_root() -> PathBuf {
    if let Some(root) = env_path("OPEN_SWAPFACE_ROOT") {
        return root;
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(found) = walk_up_for_manifest(&exe) {
            return found;
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        if let Some(found) = walk_up_for_manifest(&cwd) {
            return found;
        }
    }

    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn walk_up_for_manifest(start: &Path) -> Option<PathBuf> {
    let mut cur = if start.is_file() {
        start.parent()?
    } else {
        start
    };

    loop {
        if cur.join("models").join("manifest.json").is_file() {
            return Some(cur.to_path_buf());
        }
        match cur.parent() {
            Some(parent) => cur = parent,
            None => return None,
        }
    }
}

fn env_path(var_name: &str) -> Option<PathBuf> {
    let val = std::env::var(var_name).ok()?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    Some(p.canonicalize().unwrap_or(p))
}

fn find_tool_binary(env_var: &str, repo_root: &Path, names: &[&str]) -> Option<PathBuf> {
    if let Some(p) = env_path(env_var) {
        if p.is_file() {
            return Some(p);
        }
    }

    let portable_dir = repo_root.join("scripts").join("ffmpeg").join("bin");
    for name in names {
        let candidate = portable_dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}
