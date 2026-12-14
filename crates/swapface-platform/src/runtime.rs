//! Locating the ONNX Runtime shared library and making its dependencies loadable.
//!
//! Layout on disk (both are accepted so existing installs keep working):
//!
//! ```text
//! runtime/<platform-tag>/onnxruntime.dll | libonnxruntime.so | libonnxruntime.dylib   (preferred)
//! runtime/onnxruntime.dll                                                            (legacy flat layout)
//! ```

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::platform_tag;

/// File name of the ONNX Runtime shared library on this OS.
pub const fn ort_library_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Resolve the folder that actually holds the ONNX Runtime library.
///
/// Prefers `<base>/<platform-tag>/`, falls back to the flat `<base>/` layout. When neither
/// holds the library, returns the per-platform folder so error messages point at the
/// layout new installs should use.
pub fn resolve_runtime_dir(base: &Path) -> PathBuf {
    let tagged = base.join(platform_tag());
    if tagged.join(ort_library_name()).is_file() {
        return tagged;
    }
    if base.join(ort_library_name()).is_file() {
        return base.to_path_buf();
    }
    tagged
}

/// Full path of the ONNX Runtime library inside `runtime_dir` (already resolved).
pub fn ort_library_path(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join(ort_library_name())
}

static SEARCH_PATH_INIT: OnceLock<Result<(), String>> = OnceLock::new();

/// Make the libraries next to ONNX Runtime (CUDA, cuDNN, TensorRT, provider libraries)
/// loadable by this process. Runs once per process; later calls return the first result.
///
/// * Windows: `AddDllDirectory` plus a `PATH` prepend. It never calls the process-wide
///   `SetDefaultDllDirectories`, which strips `PATH` and breaks GPU driver loading.
/// * Linux: the dynamic loader reads `LD_LIBRARY_PATH` only at process start, so it can't be
///   changed here. The `Open Swapface.sh` launcher sets it. ONNX Runtime itself is loaded by
///   full path and finds its provider libraries beside itself; a warning is logged when CUDA
///   libraries may be missing from the search path.
/// * macOS: CoreML ships with the OS, so nothing beyond the library itself is needed.
pub fn prepare_library_search_path(runtime_dir: &Path) -> Result<(), String> {
    SEARCH_PATH_INIT
        .get_or_init(|| prepare_once(runtime_dir))
        .clone()
}

fn prepare_once(runtime_dir: &Path) -> Result<(), String> {
    if !runtime_dir.is_dir() {
        return Err(format!(
            "Runtime library folder does not exist: {}",
            runtime_dir.display()
        ));
    }

    #[cfg(windows)]
    {
        add_dll_directory(runtime_dir);
        prepend_env_path("PATH", runtime_dir);
    }

    #[cfg(target_os = "linux")]
    {
        let in_ld_path = std::env::var_os("LD_LIBRARY_PATH")
            .map(|v| std::env::split_paths(&v).any(|p| same_dir(&p, runtime_dir)))
            .unwrap_or(false);
        if !in_ld_path {
            tracing::info!(
                "{} is not on LD_LIBRARY_PATH; CUDA libraries must come from the system \
                 (start through 'Open Swapface.sh' to use the bundled ones)",
                runtime_dir.display()
            );
        }
    }

    Ok(())
}

#[cfg(windows)]
fn add_dll_directory(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;

    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide` is a valid NUL-terminated UTF-16 string that outlives the call.
    let cookie =
        unsafe { windows_sys::Win32::System::LibraryLoader::AddDllDirectory(wide.as_ptr()) };
    if cookie.is_null() {
        tracing::warn!(
            "AddDllDirectory failed for {}; relying on PATH prepend",
            dir.display()
        );
    }
}

#[cfg(windows)]
fn prepend_env_path(var: &str, dir: &Path) {
    let current = std::env::var_os(var).unwrap_or_default();
    let mut paths: Vec<PathBuf> = std::env::split_paths(&current).collect();
    if paths.iter().any(|p| same_dir(p, dir)) {
        return;
    }
    paths.insert(0, dir.to_path_buf());
    if let Ok(joined) = std::env::join_paths(&paths) {
        // SAFETY: called once, at ONNX Runtime start-up, before inference threads exist.
        unsafe { std::env::set_var(var, joined) };
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn same_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("swapface-platform-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn prefers_platform_folder() {
        let base = temp_dir("tagged");
        let tagged = base.join(platform_tag());
        std::fs::create_dir_all(&tagged).unwrap();
        std::fs::write(tagged.join(ort_library_name()), b"").unwrap();
        std::fs::write(base.join(ort_library_name()), b"").unwrap();
        assert_eq!(resolve_runtime_dir(&base), tagged);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn falls_back_to_flat_layout() {
        let base = temp_dir("flat");
        std::fs::write(base.join(ort_library_name()), b"").unwrap();
        assert_eq!(resolve_runtime_dir(&base), base);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn missing_library_points_at_platform_folder() {
        let base = temp_dir("missing");
        assert_eq!(resolve_runtime_dir(&base), base.join(platform_tag()));
        let _ = std::fs::remove_dir_all(&base);
    }
}
