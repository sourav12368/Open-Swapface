use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::Array2;
use ort::environment::Environment;
use ort::ep::cuda::ConvAlgorithmSearch;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider, ArenaExtendStrategy, ExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{TensorElementType, ValueType};

use crate::config::{AppConfig, CudnnAlgoSearch, ProfileConfig, HARD_VRAM_CAP_MB, VRAM_SAFETY_HEADROOM_MB};
use crate::error::{Result, SwapError};
use crate::onnx_pb;
use crate::registry::{ModelRegistry, RegisteredModel};
use crate::schemas::ModelRole;
use crate::telemetry::get_vram_used_mb;

/// Priority order for VRAM eviction (`recognizer` evicted first once SourceVault holds embedding;
/// `detector` & `swapper` kept longest).
pub const EVICTION_PRIORITY: &[ModelRole] = &[
    ModelRole::Recognizer,
    ModelRole::Restorer,
    ModelRole::PortraitGenerator,
    ModelRole::PortraitMotion,
    ModelRole::PortraitFeature,
    ModelRole::PortraitStitcher,
    ModelRole::PortraitEye,
    ModelRole::PortraitLip,
    ModelRole::Parser,
    ModelRole::Occlusion,
    ModelRole::Landmarker,
    ModelRole::Swapper,
    ModelRole::Detector,
];

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

/// Which GPU execution providers are tried on this OS, in chain order CUDA → DirectML →
/// CoreML, before the CPU fallback. TensorRT is layered on top of CUDA separately.
pub mod gpu_backends {
    /// NVIDIA CUDA: Windows and Linux (no NVIDIA driver exists for current macOS).
    pub const USE_CUDA: bool = cfg!(any(target_os = "windows", target_os = "linux"));
    /// DirectML (any DirectX 12 GPU: AMD, Intel, NVIDIA): Windows only.
    pub const USE_DIRECTML: bool = cfg!(target_os = "windows");
    /// CoreML (Apple GPU + Neural Engine): macOS only.
    pub const USE_COREML: bool = cfg!(target_os = "macos");
}

/// Make the libraries in `runtime_dir` (CUDA, cuDNN, TensorRT, ORT providers) loadable.
/// Per-OS details live in [`swapface_platform::runtime::prepare_library_search_path`].
pub fn prepare_runtime_dlls(runtime_dir: &Path) -> Result<()> {
    swapface_platform::runtime::prepare_library_search_path(runtime_dir).map_err(|reason| {
        SwapError::RuntimeLoad {
            path: runtime_dir.to_path_buf(),
            reason,
        }
    })
}

/// Initialize the process-global ONNX Runtime `Environment` from the platform's library in
/// `runtime_dir` (`onnxruntime.dll`, `libonnxruntime.so` or `libonnxruntime.dylib`).
pub fn ensure_ort_initialized(runtime_dir: &Path) -> Result<Environment> {
    prepare_runtime_dlls(runtime_dir)?;
    let lib_path = swapface_platform::runtime::ort_library_path(runtime_dir);

    let res = ORT_ENV.get_or_init(|| {
        if !lib_path.is_file() {
            return Err(format!("Missing ONNX Runtime library at {}", lib_path.display()));
        }
        let builder = ort::init_from(&lib_path).map_err(|e| e.to_string())?;
        builder
            .with_name("open-swapface")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    });

    match res {
        Ok(env) => Ok(env.clone()),
        Err(reason) => Err(SwapError::RuntimeLoad {
            path: lib_path,
            reason: reason.clone(),
        }),
    }
}

/// Runtime-inspected tensor input/output metadata from an active ORT `Session`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorPortMeta {
    pub name: String,
    pub elem_type: TensorElementType,
    pub shape: Vec<i64>,
}

/// Live ORT session with runtime-queried I/O dtypes, thread-safe lock, and cached `emap`.
pub struct LoadedSession {
    pub model: RegisteredModel,
    pub session: Mutex<Session>,
    pub active_provider: String,
    pub inputs: Vec<TensorPortMeta>,
    pub outputs: Vec<TensorPortMeta>,
    pub alloc_vram_mb: f32,
    emap_cache: Mutex<Option<Option<Array2<f32>>>>,
}

impl LoadedSession {
    pub fn input_names(&self) -> Vec<&str> {
        self.inputs.iter().map(|i| i.name.as_str()).collect()
    }

    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.iter().map(|o| o.name.as_str()).collect()
    }

    pub fn primary_input(&self) -> Option<&TensorPortMeta> {
        self.inputs.first()
    }

    pub fn primary_output(&self) -> Option<&TensorPortMeta> {
        self.outputs.first()
    }

    /// True if the primary input expects `TensorElementType::Float16` at runtime.
    pub fn primary_input_is_f16(&self) -> bool {
        self.inputs
            .first()
            .map(|i| i.elem_type == TensorElementType::Float16)
            .unwrap_or(false)
    }

    /// Lazily extract and cache the `(512, 512)` `emap` matrix if configured on this swapper model.
    pub fn emap_matrix(&self) -> Result<Option<Array2<f32>>> {
        let mut guard = self.emap_cache.lock().expect("emap cache lock poisoned");
        if let Some(cached) = guard.as_ref() {
            return Ok(cached.clone());
        }
        if !self.model.use_emap() {
            *guard = Some(None);
            return Ok(None);
        }
        let extracted = onnx_pb::extract_emap_from_file(&self.model.path)?;
        *guard = Some(extracted.clone());
        Ok(extracted)
    }
}

/// Process-wide WDDM ORT CUDA BFC arena accounting.
#[derive(Default)]
struct ProcessCudaAccounting {
    baseline_nvml_mb: Option<f32>,
    ctx_overhead_mb: f32,
    reusable_arena_mb: f32,
    max_obs_nvml_mb: f32,
    active_allocs: HashMap<(usize, String), f32>,
}

static PROC_CUDA: std::sync::LazyLock<Mutex<ProcessCudaAccounting>> =
    std::sync::LazyLock::new(|| Mutex::new(ProcessCudaAccounting::default()));

/// Manages lazy ORT session creation, `<= 3072 / 3276 MiB` VRAM cap enforcement, and priority eviction.
pub struct VramManager {
    config: AppConfig,
    registry: Arc<ModelRegistry>,
    state: Mutex<VramState>,
}

struct VramState {
    profile: ProfileConfig,
    prefer_fp16: bool,
    sessions: HashMap<String, Arc<LoadedSession>>,
    role_to_id: HashMap<ModelRole, String>,
    explicitly_trusted: HashSet<String>,
}

impl VramManager {
    pub fn new(config: AppConfig, registry: Arc<ModelRegistry>, profile: ProfileConfig) -> Self {
        Self {
            config,
            registry,
            state: Mutex::new(VramState {
                profile,
                prefer_fp16: true,
                sessions: HashMap::new(),
                role_to_id: HashMap::new(),
                explicitly_trusted: HashSet::new(),
            }),
        }
    }

    fn mgr_key(&self) -> usize {
        self as *const Self as usize
    }

    pub fn registry(&self) -> &Arc<ModelRegistry> {
        &self.registry
    }

    pub fn profile(&self) -> ProfileConfig {
        self.state.lock().expect("vram lock poisoned").profile.clone()
    }

    pub fn set_prefer_fp16(&self, prefer_fp16: bool) {
        self.state.lock().expect("vram lock poisoned").prefer_fp16 = prefer_fp16;
    }

    pub fn effective_vram_cap_mb(&self) -> u32 {
        let guard = self.state.lock().expect("vram lock poisoned");
        guard
            .profile
            .vram_cap_mb
            .min(self.config.hard_vram_cap_mb)
            .min(HARD_VRAM_CAP_MB)
    }

    pub fn loaded_model_ids(&self) -> Vec<String> {
        let guard = self.state.lock().expect("vram lock poisoned");
        let mut ids: Vec<String> = guard.sessions.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn is_loaded(&self, model_id: &str) -> bool {
        self.state
            .lock()
            .expect("vram lock poisoned")
            .sessions
            .contains_key(model_id)
    }

    pub fn get_loaded_for_role(&self, role: ModelRole) -> Option<Arc<LoadedSession>> {
        let guard = self.state.lock().expect("vram lock poisoned");
        let mid = guard.role_to_id.get(&role)?;
        guard.sessions.get(mid).cloned()
    }

    /// Sum of estimated VRAM (MiB) for models currently loaded in this manager,
    /// independent of memory held by other processes on the GPU.
    pub fn tracked_model_vram_mb(&self) -> f32 {
        let guard = self.state.lock().expect("vram lock poisoned");
        guard
            .sessions
            .values()
            .map(|s| s.model.est_vram_mb as f32)
            .sum()
    }

    pub fn current_vram_used_mb(&self) -> f32 {
        let nvml_total = get_vram_used_mb(0);
        let tracked_mb = self.tracked_model_vram_mb();

        let mgr_id = self.mgr_key();
        let (baseline, ctx_mb, arena_slack) = {
            let mut proc = PROC_CUDA.lock().expect("proc cuda lock poisoned");
            let base = proc
                .baseline_nvml_mb
                .map(|b| b.min(nvml_total))
                .unwrap_or(nvml_total);
            let other_active: f32 = proc
                .active_allocs
                .iter()
                .filter(|((id, _), _)| *id != mgr_id)
                .map(|(_, &v)| v)
                .sum();
            let total_active = tracked_mb + other_active;
            if total_active > 0.0 && nvml_total > proc.max_obs_nvml_mb {
                proc.max_obs_nvml_mb = nvml_total;
            }
            (base, proc.ctx_overhead_mb, proc.reusable_arena_mb)
        };

        let max_possible_slack = (nvml_total - baseline - ctx_mb - tracked_mb).max(0.0);
        let reusable_arena = arena_slack.min(max_possible_slack);
        let active_nvml = (nvml_total - reusable_arena).max(0.0);
        let v = active_nvml.max(tracked_mb);
        (v * 10.0).round() / 10.0
    }

    pub fn primary_execution_provider(&self) -> String {
        let guard = self.state.lock().expect("vram lock poisoned");
        for sess in guard.sessions.values() {
            if sess.active_provider == "CUDAExecutionProvider" {
                return sess.active_provider.clone();
            }
        }
        if let Some(first) = guard.sessions.values().next() {
            return first.active_provider.clone();
        }
        drop(guard);

        if ensure_ort_initialized(&self.config.runtime_dir).is_ok() {
            if gpu_backends::USE_CUDA && ep::CUDA::is_available().unwrap_or(false) {
                return "CUDAExecutionProvider".to_string();
            }
            if gpu_backends::USE_DIRECTML && ep::DirectML::is_available().unwrap_or(false) {
                return "DmlExecutionProvider".to_string();
            }
            if gpu_backends::USE_COREML && ep::CoreML::is_available().unwrap_or(false) {
                return "CoreMLExecutionProvider".to_string();
            }
        }
        "CPUExecutionProvider".to_string()
    }

    pub fn update_profile(&self, profile: ProfileConfig) -> Vec<String> {
        let mut guard = self.state.lock().expect("vram lock poisoned");
        guard.profile = profile.clone();
        let mut evicted = Vec::new();
        if !profile.restorer_allowed {
            evicted.extend(self.evict_role_locked(&mut guard, ModelRole::Restorer));
        }
        let cap_mb = guard
            .profile
            .vram_cap_mb
            .min(self.config.hard_vram_cap_mb)
            .min(HARD_VRAM_CAP_MB);
        evicted.extend(self.evict_until_fits_locked(&mut guard, 0, cap_mb, &HashSet::new()));
        evicted
    }

    pub fn unload_model(&self, model_id: &str) -> bool {
        let mut guard = self.state.lock().expect("vram lock poisoned");
        let Some(sess) = guard.sessions.remove(model_id) else {
            return false;
        };
        let role = sess.model.role;
        if guard.role_to_id.get(&role).map(|s| s.as_str()) == Some(model_id) {
            guard.role_to_id.remove(&role);
        }
        self.release_session(sess);
        true
    }

    pub fn unload_all(&self) -> Vec<String> {
        let mut guard = self.state.lock().expect("vram lock poisoned");
        let ids: Vec<String> = guard.sessions.keys().cloned().collect();
        let sessions: Vec<Arc<LoadedSession>> = guard.sessions.drain().map(|(_, s)| s).collect();
        guard.role_to_id.clear();
        drop(guard);
        for sess in sessions {
            self.release_session(sess);
        }
        ids
    }

    fn release_session(&self, sess: Arc<LoadedSession>) {
        let is_gpu = sess.active_provider == "CUDAExecutionProvider"
            || sess.active_provider == "TensorrtExecutionProvider";
        let nvml_before = if is_gpu { get_vram_used_mb(0) } else { 0.0 };
        let alloc_mb = sess.alloc_vram_mb;
        let model_id = sess.model.id.clone();
        drop(sess);

        let mgr_id = self.mgr_key();
        let remaining_active: f32 = {
            let mut proc = PROC_CUDA.lock().expect("proc cuda lock poisoned");
            proc.active_allocs.remove(&(mgr_id, model_id));
            proc.active_allocs.values().sum()
        };

        if is_gpu {
            let nvml_after = get_vram_used_mb(0);
            let os_freed = (nvml_before - nvml_after).max(0.0);
            let retained = (alloc_mb - os_freed).max(0.0);
            let mut proc = PROC_CUDA.lock().expect("proc cuda lock poisoned");
            proc.reusable_arena_mb += retained;
            if remaining_active <= 0.0 {
                if let Some(base) = proc.baseline_nvml_mb {
                    if proc.max_obs_nvml_mb > base {
                        let observed_arena = (nvml_after.min(proc.max_obs_nvml_mb)
                            - base
                            - proc.ctx_overhead_mb)
                            .max(0.0);
                        proc.reusable_arena_mb = proc.reusable_arena_mb.max(observed_arena);
                    }
                }
            }
        }
    }

    fn evict_role_locked(&self, guard: &mut VramState, role: ModelRole) -> Vec<String> {
        let Some(mid) = guard.role_to_id.remove(&role) else {
            return Vec::new();
        };
        if let Some(sess) = guard.sessions.remove(&mid) {
            self.release_session(sess);
            vec![mid]
        } else {
            Vec::new()
        }
    }

    fn tracked_vram_locked(guard: &VramState) -> f32 {
        guard
            .sessions
            .values()
            .map(|s| s.model.est_vram_mb as f32)
            .sum()
    }

    fn evict_until_fits_locked(
        &self,
        guard: &mut VramState,
        incoming_mb: u32,
        cap_mb: u32,
        exclude_roles: &HashSet<ModelRole>,
    ) -> Vec<String> {
        let mut evicted = Vec::new();
        let headroom = if incoming_mb > 0 {
            VRAM_SAFETY_HEADROOM_MB
        } else {
            0
        };
        for &role in EVICTION_PRIORITY {
            let used = Self::tracked_vram_locked(guard);
            if used + (incoming_mb as f32) + (headroom as f32) <= (cap_mb as f32) {
                break;
            }
            if exclude_roles.contains(&role) {
                continue;
            }
            evicted.extend(self.evict_role_locked(guard, role));
        }
        evicted
    }

    fn create_ort_session(
        &self,
        model_path: &Path,
        profile: &ProfileConfig,
        cap_mb: u32,
        force_cpu: bool,
    ) -> Result<(Session, String)> {
        let env = ensure_ort_initialized(&self.config.runtime_dir)?;

        let build_base = || -> Result<ort::session::builder::SessionBuilder> {
            let builder = Session::builder(&env)?
                .with_intra_threads(profile.intra_threads.max(1))?
                .with_inter_threads(1)?
                // ORT's pool threads busy-wait after each run by default. With several sessions
                // per engine that starves the rayon workers doing masks and blending on the CPU.
                .with_intra_op_spinning(false)?
                .with_inter_op_spinning(false)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                .with_memory_pattern(true)?;
            Ok(builder)
        };

        if force_cpu {
            let mut builder = build_base()?
                .with_execution_providers([ep::CPU::default().with_arena_allocator(true).build()])?;
            let sess = builder.commit_from_file(model_path)?;
            return Ok((sess, "CPUExecutionProvider".to_string()));
        }

        // Per-OS GPU chain (see `gpu_backends`), always ending on CPU:
        //   Windows: CUDA → CUDA (low memory) → DirectML → CPU
        //   Linux:   CUDA → CUDA (low memory) → CPU
        //   macOS:   CoreML → CPU
        if gpu_backends::USE_CUDA {
            if let Some(found) = self.try_cuda_sessions(&build_base, model_path, profile, cap_mb)? {
                return Ok(found);
            }
        }
        if gpu_backends::USE_DIRECTML {
            let dml = ep::DirectML::default()
                .with_device_id(0)
                .build()
                .error_on_failure();
            if let Ok(mut builder) = build_base()?.with_execution_providers([dml]) {
                match builder.commit_from_file(model_path) {
                    Ok(sess) => return Ok((sess, "DmlExecutionProvider".to_string())),
                    Err(err) => tracing::warn!(
                        "DirectML EP failed for {}: {err}; falling back to CPU",
                        model_path.display()
                    ),
                }
            }
        }
        if gpu_backends::USE_COREML {
            let cache_dir = self.config.models_dir.join(".coreml_cache");
            let _ = std::fs::create_dir_all(&cache_dir);
            let coreml = ep::CoreML::default()
                .with_model_format(ep::coreml::ModelFormat::MLProgram)
                .with_compute_units(ep::coreml::ComputeUnits::All)
                .with_model_cache_dir(cache_dir.to_string_lossy())
                .build()
                .error_on_failure();
            if let Ok(mut builder) = build_base()?.with_execution_providers([coreml]) {
                match builder.commit_from_file(model_path) {
                    Ok(sess) => return Ok((sess, "CoreMLExecutionProvider".to_string())),
                    Err(err) => tracing::warn!(
                        "CoreML EP failed for {}: {err}; falling back to CPU",
                        model_path.display()
                    ),
                }
            }
        }

        let mut builder = build_base()?
            .with_execution_providers([ep::CPU::default().with_arena_allocator(true).build()])?;
        let sess = builder.commit_from_file(model_path)?;
        Ok((sess, "CPUExecutionProvider".to_string()))
    }

    /// CUDA attempts: first with the profile's full memory cap and cuDNN search mode, then a
    /// conservative low-memory retry. `None` when both fail (the caller moves down the chain).
    fn try_cuda_sessions(
        &self,
        build_base: &dyn Fn() -> Result<ort::session::builder::SessionBuilder>,
        model_path: &Path,
        profile: &ProfileConfig,
        cap_mb: u32,
    ) -> Result<Option<(Session, String)>> {
        // 1. Primary CUDA EP: device_id=0, kSameAsRequested, gpu_mem_limit=cap_mb*1024*1024,
        //    Heuristic, cudnn_conv_use_max_workspace=0, do_copy_in_default_stream=1.
        let algo = match profile.cudnn_algo {
            CudnnAlgoSearch::Heuristic => ConvAlgorithmSearch::Heuristic,
            CudnnAlgoSearch::Exhaustive => ConvAlgorithmSearch::Exhaustive,
            CudnnAlgoSearch::Default => ConvAlgorithmSearch::Default,
        };
        let cuda_primary = ep::CUDA::default()
            .with_device_id(0)
            .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
            .with_memory_limit((cap_mb as usize) * 1024 * 1024)
            .with_conv_algorithm_search(algo)
            .with_conv_max_workspace(false)
            .with_arbitrary_config("do_copy_in_default_stream", "1")
            .build()
            .error_on_failure();

        if let Ok(mut builder) = build_base()?.with_execution_providers([cuda_primary]) {
            match builder.commit_from_file(model_path) {
                Ok(sess) => return Ok(Some((sess, "CUDAExecutionProvider".to_string()))),
                Err(err) => {
                    tracing::warn!(
                        "Primary CUDA EP failed for {}: {err}; trying conservative CUDA",
                        model_path.display()
                    );
                }
            }
        }

        // 2. Conservative CUDA EP: min(cap_mb, 1536) MiB, Default algo, max_workspace=0.
        let low_mem_mb = cap_mb.min(1536).max(384);
        let cuda_conservative = ep::CUDA::default()
            .with_device_id(0)
            .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
            .with_memory_limit((low_mem_mb as usize) * 1024 * 1024)
            .with_conv_algorithm_search(ConvAlgorithmSearch::Default)
            .with_conv_max_workspace(false)
            .with_arbitrary_config("do_copy_in_default_stream", "1")
            .build()
            .error_on_failure();

        if let Ok(mut builder) = build_base()?.with_execution_providers([cuda_conservative]) {
            match builder.commit_from_file(model_path) {
                Ok(sess) => return Ok(Some((sess, "CUDAExecutionProvider".to_string()))),
                Err(err) => {
                    tracing::warn!(
                        "Conservative CUDA EP failed for {}: {err}; trying the next backend",
                        model_path.display()
                    );
                }
            }
        }

        Ok(None)
    }

    pub fn load_model(
        &self,
        model_id: &str,
        allow_unverified: bool,
        force_cpu: bool,
        exclude_roles: Option<&HashSet<ModelRole>>,
    ) -> Result<(Arc<LoadedSession>, Vec<String>)> {
        let entry = self
            .registry
            .get(model_id)
            .filter(|m| m.present)
            .ok_or_else(|| SwapError::ModelNotFound(format!("Model '{model_id}' is not present on disk.")))?;

        if entry.signature_valid == Some(false) {
            return Err(SwapError::ModelVerification(
                entry
                    .validation_error
                    .clone()
                    .unwrap_or_else(|| format!("Model '{model_id}' failed ONNX structure validation.")),
            ));
        }
        if entry.hash_mismatch {
            return Err(SwapError::ModelVerification(
                entry
                    .validation_error
                    .clone()
                    .unwrap_or_else(|| format!("Model '{model_id}' failed SHA-256 verification.")),
            ));
        }

        let mut guard = self.state.lock().expect("vram lock poisoned");
        let trusted = entry.verified
            || allow_unverified
            || guard.explicitly_trusted.contains(model_id)
            || self.config.allow_unverified_models;
        if !trusted {
            return Err(SwapError::ModelVerification(format!(
                "Model '{model_id}' has no verified SHA-256 hash; pass allow_unverified=true."
            )));
        }
        if allow_unverified && !entry.verified {
            guard.explicitly_trusted.insert(model_id.to_string());
        }

        if entry.role == ModelRole::Restorer && !guard.profile.restorer_allowed {
            return Err(SwapError::VramBudgetExceeded(format!(
                "Face restorer '{model_id}' is disabled in the '{}' profile.",
                guard.profile.name.as_str()
            )));
        }

        if let Some(existing) = guard.sessions.get(model_id) {
            return Ok((Arc::clone(existing), Vec::new()));
        }

        let mut evicted = Vec::new();
        if guard.role_to_id.contains_key(&entry.role) {
            evicted.extend(self.evict_role_locked(&mut guard, entry.role));
        }

        let mut protected = exclude_roles.cloned().unwrap_or_default();
        protected.insert(entry.role);
        let cap_mb = guard
            .profile
            .vram_cap_mb
            .min(self.config.hard_vram_cap_mb)
            .min(HARD_VRAM_CAP_MB);
        evicted.extend(self.evict_until_fits_locked(&mut guard, entry.est_vram_mb, cap_mb, &protected));

        let projected = Self::tracked_vram_locked(&guard)
            + (entry.est_vram_mb as f32)
            + (VRAM_SAFETY_HEADROOM_MB as f32);
        if projected > cap_mb as f32 && !force_cpu {
            for &fallback_role in EVICTION_PRIORITY {
                if fallback_role == entry.role {
                    continue;
                }
                evicted.extend(self.evict_role_locked(&mut guard, fallback_role));
                let cur_proj = Self::tracked_vram_locked(&guard)
                    + (entry.est_vram_mb as f32)
                    + (VRAM_SAFETY_HEADROOM_MB as f32);
                if cur_proj <= cap_mb as f32 {
                    break;
                }
            }
            let final_proj = Self::tracked_vram_locked(&guard)
                + (entry.est_vram_mb as f32)
                + (VRAM_SAFETY_HEADROOM_MB as f32);
            if final_proj > cap_mb as f32 {
                return Err(SwapError::VramBudgetExceeded(format!(
                    "Cannot fit '{model_id}' (~{} MiB) within {cap_mb} MiB VRAM cap.",
                    entry.est_vram_mb
                )));
            }
        }

        let profile_snapshot = guard.profile.clone();
        drop(guard);

        let nvml_before = get_vram_used_mb(0);
        {
            let mut proc = PROC_CUDA.lock().expect("proc cuda lock poisoned");
            proc.baseline_nvml_mb = Some(
                proc.baseline_nvml_mb
                    .map(|b| b.min(nvml_before))
                    .unwrap_or(nvml_before),
            );
        }

        let (ort_sess, active_ep) =
            self.create_ort_session(&entry.path, &profile_snapshot, cap_mb, force_cpu)?;
        let nvml_after = get_vram_used_mb(0);

        let mut alloc_mb = 0.0f32;
        if active_ep == "CUDAExecutionProvider" || active_ep == "TensorrtExecutionProvider" {
            let delta = (nvml_after - nvml_before).max(0.0);
            let mut proc = PROC_CUDA.lock().expect("proc cuda lock poisoned");
            let model_delta = if proc.ctx_overhead_mb == 0.0 && delta > 0.0 {
                proc.ctx_overhead_mb = (delta * 0.45).clamp(150.0, 450.0);
                (delta - proc.ctx_overhead_mb).max(0.0)
            } else {
                delta
            };
            alloc_mb = model_delta.max(entry.est_vram_mb as f32);
            let reused = proc.reusable_arena_mb.min((alloc_mb - model_delta).max(0.0));
            proc.reusable_arena_mb -= reused;
            proc.active_allocs
                .insert((self.mgr_key(), model_id.to_string()), entry.est_vram_mb as f32);
            if nvml_after > proc.max_obs_nvml_mb {
                proc.max_obs_nvml_mb = nvml_after;
            }
        }

        let inputs = extract_outlet_meta(ort_sess.inputs());
        let outputs = extract_outlet_meta(ort_sess.outputs());

        let loaded = Arc::new(LoadedSession {
            model: entry.clone(),
            session: Mutex::new(ort_sess),
            active_provider: active_ep,
            inputs,
            outputs,
            alloc_vram_mb: alloc_mb,
            emap_cache: Mutex::new(None),
        });

        let mut guard = self.state.lock().expect("vram lock poisoned");
        guard.sessions.insert(model_id.to_string(), Arc::clone(&loaded));
        guard.role_to_id.insert(entry.role, model_id.to_string());
        Ok((loaded, evicted))
    }

    pub fn ensure_role_loaded(
        &self,
        role: ModelRole,
        preferred_id: Option<&str>,
        allow_unverified: bool,
        exclude_roles: Option<&HashSet<ModelRole>>,
    ) -> Result<Arc<LoadedSession>> {
        let prefer_fp16 = {
            let guard = self.state.lock().expect("vram lock poisoned");
            if let Some(mid) = guard.role_to_id.get(&role) {
                if let Some(existing) = guard.sessions.get(mid) {
                    if preferred_id.is_none() || preferred_id == Some(existing.model.id.as_str()) {
                        return Ok(Arc::clone(existing));
                    }
                }
            }
            guard.prefer_fp16
        };

        let candidate = self
            .registry
            .find_default_for_role(role, allow_unverified, prefer_fp16, preferred_id)
            .ok_or_else(|| {
                SwapError::ModelNotFound(format!(
                    "No verified/available '{}' model found in {}",
                    role.as_str(),
                    self.config.checkpoints_dir.display()
                ))
            })?;

        let (loaded, _) = self.load_model(&candidate.id, allow_unverified, false, exclude_roles)?;
        Ok(loaded)
    }

    pub fn ensure_optional_role(
        &self,
        role: ModelRole,
        preferred_id: Option<&str>,
        exclude_roles: Option<&HashSet<ModelRole>>,
    ) -> Option<Arc<LoadedSession>> {
        self.ensure_role_loaded(role, preferred_id, false, exclude_roles)
            .ok()
    }
}

fn extract_outlet_meta(outlets: &[ort::value::Outlet]) -> Vec<TensorPortMeta> {
    outlets
        .iter()
        .map(|outlet| {
            let (elem_type, shape) = match outlet.dtype() {
                ValueType::Tensor { ty, shape, .. } => (*ty, shape.iter().copied().collect()),
                _ => (TensorElementType::Undefined, Vec::new()),
            };
            TensorPortMeta {
                name: outlet.name().to_string(),
                elem_type,
                shape,
            }
        })
        .collect()
}
