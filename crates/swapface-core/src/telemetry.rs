use std::sync::{Mutex, OnceLock};

use nvml_wrapper::enum_wrappers::device::TemperatureSensor;
use nvml_wrapper::Nvml;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

use crate::config::{AppConfig, HARD_VRAM_CAP_MB, ProfileConfig};
use crate::schemas::{
    CpuTelemetry, GpuTelemetry, HardwareCapabilities, HardwareReport, RamTelemetry,
};

static NVML_INSTANCE: OnceLock<Option<Nvml>> = OnceLock::new();

fn get_nvml() -> Option<&'static Nvml> {
    NVML_INSTANCE
        .get_or_init(|| match Nvml::init() {
            Ok(nvml) => Some(nvml),
            Err(err) => {
                tracing::debug!("NVML unavailable (graceful fallback): {err}");
                None
            }
        })
        .as_ref()
}

/// Fast query for total used VRAM in MiB on GPU `device_index` (returns `0.0` if NVML unavailable).
pub fn get_vram_used_mb(device_index: u32) -> f32 {
    let Some(nvml) = get_nvml() else {
        return 0.0;
    };
    let Ok(device) = nvml.device_by_index(device_index) else {
        return 0.0;
    };
    let Ok(mem) = device.memory_info() else {
        return 0.0;
    };
    let mib = 1024.0 * 1024.0;
    ((mem.used as f64 / mib) * 10.0).round() as f32 / 10.0
}

/// Query total VRAM in MiB on GPU `device_index` (`None` if NVML unavailable).
pub fn get_vram_total_mb(device_index: u32) -> Option<f32> {
    let nvml = get_nvml()?;
    let device = nvml.device_by_index(device_index).ok()?;
    let mem = device.memory_info().ok()?;
    let mib = 1024.0 * 1024.0;
    Some(((mem.total as f64 / mib) * 10.0).round() as f32 / 10.0)
}

/// Collect NVIDIA GPU telemetry with independent per-field NVML error guards.
pub fn collect_gpu_telemetry(vram_budget_mb: u32, device_index: u32) -> Option<GpuTelemetry> {
    let nvml = get_nvml()?;
    let count = nvml.device_count().ok()?;
    if device_index >= count {
        return None;
    }
    let device = nvml.device_by_index(device_index).ok()?;

    let name = device.name().unwrap_or_else(|_| "NVIDIA GPU".to_string());
    let driver_version = nvml.sys_driver_version().ok();
    let compute_capability = device
        .cuda_compute_capability()
        .ok()
        .map(|cc| format!("{}.{}", cc.major, cc.minor));

    let mib = 1024.0 * 1024.0;
    let (vram_total_mb, vram_used_mb, vram_free_mb) = match device.memory_info() {
        Ok(mem) => (
            ((mem.total as f64 / mib) * 10.0).round() as f32 / 10.0,
            ((mem.used as f64 / mib) * 10.0).round() as f32 / 10.0,
            ((mem.free as f64 / mib) * 10.0).round() as f32 / 10.0,
        ),
        Err(_) => (0.0, 0.0, 0.0),
    };

    let gpu_util_pct = device.utilization_rates().ok().map(|u| u.gpu as f32);
    let temp_c = device
        .temperature(TemperatureSensor::Gpu)
        .ok()
        .map(|t| t as f32);
    let power_watts = device
        .power_usage()
        .ok()
        .map(|mw| ((mw as f64 / 1000.0) * 100.0).round() as f32 / 100.0);
    let power_limit_watts = device
        .enforced_power_limit()
        .or_else(|_| device.power_management_limit())
        .ok()
        .map(|mw| ((mw as f64 / 1000.0) * 10.0).round() as f32 / 10.0);
    let pstate = device
        .performance_state()
        .ok()
        .map(|p| format!("{p:?}"));

    Some(GpuTelemetry {
        name,
        driver_version,
        compute_capability,
        vram_total_mb,
        vram_used_mb,
        vram_free_mb,
        vram_budget_mb,
        gpu_util_pct,
        temp_c,
        power_watts,
        power_limit_watts,
        pstate,
    })
}

/// Live hardware telemetry and capability probe backed by `nvml-wrapper` + `sysinfo`.
pub struct TelemetryService {
    sys: Mutex<System>,
    ffmpeg_path: Option<String>,
    ffprobe_path: Option<String>,
}

impl TelemetryService {
    pub fn new(config: &AppConfig) -> Self {
        let mut sys = System::new_with_specifics(
            RefreshKind::nothing()
                .with_cpu(CpuRefreshKind::everything())
                .with_memory(MemoryRefreshKind::everything()),
        );
        // Prime initial CPU usage baseline.
        sys.refresh_cpu_usage();
        sys.refresh_memory();

        Self {
            sys: Mutex::new(sys),
            ffmpeg_path: config.find_ffmpeg().map(|p| p.to_string_lossy().into_owned()),
            ffprobe_path: config.find_ffprobe().map(|p| p.to_string_lossy().into_owned()),
        }
    }

    /// Compute effective VRAM budget in MiB for the active GPU, bounded by `HARD_VRAM_CAP_MB` (3276 MiB).
    pub fn effective_vram_mb(&self, cap_mb: u32) -> u32 {
        let clamped = cap_mb.clamp(512, HARD_VRAM_CAP_MB);
        if let Some(total_mb) = get_vram_total_mb(0) {
            let hw_cap = (total_mb as u32).saturating_sub(256).max(512);
            clamped.min(hw_cap).min(HARD_VRAM_CAP_MB)
        } else {
            clamped
        }
    }

    pub fn collect_cpu_telemetry(&self) -> CpuTelemetry {
        let mut sys = self.sys.lock().expect("sysinfo lock poisoned");
        sys.refresh_cpu_usage();
        let cpus = sys.cpus();
        let name = cpus
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_string());
        let physical_cores = sys.physical_core_count().unwrap_or(1).max(1);
        let logical_processors = cpus.len().max(physical_cores);
        let usage_pct = (sys.global_cpu_usage() * 10.0).round() / 10.0;
        CpuTelemetry {
            name,
            physical_cores,
            logical_processors,
            usage_pct,
        }
    }

    pub fn collect_ram_telemetry(&self) -> RamTelemetry {
        let mut sys = self.sys.lock().expect("sysinfo lock poisoned");
        sys.refresh_memory();
        let mib = 1024.0 * 1024.0;
        let total = sys.total_memory() as f64;
        let avail = sys.available_memory() as f64;
        let used = sys.used_memory() as f64;
        let used_pct = if total > 0.0 {
            ((used / total) * 1000.0).round() as f32 / 10.0
        } else {
            0.0
        };
        RamTelemetry {
            total_mb: ((total / mib) * 10.0).round() as f32 / 10.0,
            available_mb: ((avail / mib) * 10.0).round() as f32 / 10.0,
            used_pct,
        }
    }

    pub fn collect_gpu_telemetry(&self, vram_budget_mb: u32) -> Option<GpuTelemetry> {
        collect_gpu_telemetry(self.effective_vram_mb(vram_budget_mb), 0)
    }

    pub fn hardware_report(
        &self,
        profile: &ProfileConfig,
        caps: HardwareCapabilities,
    ) -> HardwareReport {
        let budget = self.effective_vram_mb(profile.vram_cap_mb);
        let mut capabilities = caps;
        if capabilities.ffmpeg_path.is_none() {
            capabilities.ffmpeg_path = self.ffmpeg_path.clone();
        }
        if capabilities.ffprobe_path.is_none() {
            capabilities.ffprobe_path = self.ffprobe_path.clone();
        }
        HardwareReport {
            cpu: self.collect_cpu_telemetry(),
            ram: self.collect_ram_telemetry(),
            gpu: collect_gpu_telemetry(budget, 0),
            capabilities,
        }
    }
}
