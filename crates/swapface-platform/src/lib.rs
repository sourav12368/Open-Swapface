//! OS-specific glue for Open Swapface.
//!
//! Everything that differs between Windows, Linux and macOS lives here, so the engine,
//! video and GUI crates stay platform-neutral:
//!
//! * [`runtime`]: where the ONNX Runtime shared library lives and how the loader finds its
//!   neighbours (CUDA/cuDNN on Windows and Linux).
//! * [`tools`]: locating `ffmpeg` / `ffprobe` and spawning them without a console window.
//! * [`shell`]: opening a file with the default app and revealing it in the file manager.
//! * [`cameras`]: read-only probe for installed virtual cameras.

pub mod cameras;
pub mod runtime;
pub mod shell;
pub mod tools;

/// The operating system this binary was built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Windows,
    Linux,
    MacOs,
    Other,
}

impl Os {
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Os::Windows
        } else if cfg!(target_os = "linux") {
            Os::Linux
        } else if cfg!(target_os = "macos") {
            Os::MacOs
        } else {
            Os::Other
        }
    }

    /// Short lowercase name used in folder names (`windows`, `linux`, `macos`).
    pub const fn slug(self) -> &'static str {
        match self {
            Os::Windows => "windows",
            Os::Linux => "linux",
            Os::MacOs => "macos",
            Os::Other => "other",
        }
    }
}

/// CPU architecture slug used in folder names (`x64`, `arm64`).
pub const fn arch_slug() -> &'static str {
    if cfg!(target_arch = "x86_64") {
        "x64"
    } else if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "unknown"
    }
}

/// Platform tag such as `windows-x64`, `linux-x64` or `macos-arm64`.
///
/// Per-platform files (ONNX Runtime libraries, portable FFmpeg) live in folders named by it.
pub fn platform_tag() -> String {
    format!("{}-{}", Os::current().slug(), arch_slug())
}

/// File name of an executable on this OS (`ffmpeg` → `ffmpeg.exe` on Windows).
pub fn exe_name(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_tag_has_os_and_arch() {
        let tag = platform_tag();
        assert!(tag.starts_with(Os::current().slug()));
        assert!(tag.ends_with(arch_slug()));
    }

    #[test]
    fn exe_name_matches_os() {
        let name = exe_name("ffmpeg");
        if cfg!(windows) {
            assert_eq!(name, "ffmpeg.exe");
        } else {
            assert_eq!(name, "ffmpeg");
        }
    }
}
