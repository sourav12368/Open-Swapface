//! Lightweight stage timers and cached env flags for `OSWF_PROFILE_STAGES` / `OSWF_DIAG_DIR`.

use std::sync::OnceLock;

/// Cached check for `OSWF_PROFILE_STAGES` so hot loops avoid repeated OS env lookups.
#[inline]
pub fn stage_profiling_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OSWF_PROFILE_STAGES").is_some())
}

/// Cached `(dir, tag)` for `OSWF_DIAG_DIR` / `OSWF_DIAG_TAG`.
#[inline]
pub fn diag_dir_and_tag() -> Option<(&'static str, &'static str)> {
    static DIAG: OnceLock<Option<(String, String)>> = OnceLock::new();
    DIAG.get_or_init(|| {
        let dir = std::env::var("OSWF_DIAG_DIR").ok()?;
        if dir.is_empty() {
            return None;
        }
        let tag = std::env::var("OSWF_DIAG_TAG").unwrap_or_else(|_| "diag".into());
        Some((dir, tag))
    })
    .as_ref()
    .map(|(d, t)| (d.as_str(), t.as_str()))
}

/// Sub-step timer for `OSWF_PROFILE_STAGES` diagnostics; does nothing when the variable is unset.
pub struct StageLap {
    pub on: bool,
    t: std::time::Instant,
    parts: Vec<(&'static str, f64)>,
}

impl StageLap {
    #[inline]
    pub fn new() -> Self {
        let on = stage_profiling_enabled();
        Self {
            on,
            t: std::time::Instant::now(),
            parts: Vec::new(),
        }
    }

    #[inline]
    pub fn lap(&mut self, name: &'static str) {
        if self.on {
            self.parts.push((name, self.t.elapsed().as_secs_f64() * 1000.0));
            self.t = std::time::Instant::now();
        }
    }

    #[inline]
    pub fn print(&self, label: &str) {
        if self.on {
            let parts: Vec<String> = self.parts.iter().map(|(n, ms)| format!("{n}={ms:.1}")).collect();
            eprintln!("  [{label}] {}", parts.join(" "));
        }
    }
}
