//! Finding external tools (`ffmpeg`, `ffprobe`) and spawning them quietly.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{exe_name, platform_tag};

/// Find an external tool by its stem (`"ffmpeg"`), in this order:
///
/// 1. the file named by environment variable `env_var`, if set;
/// 2. `<repo_root>/scripts/ffmpeg/<platform-tag>/bin/` (bundled, per platform);
/// 3. `<repo_root>/scripts/ffmpeg/bin/` (legacy Windows layout);
/// 4. every folder on `PATH`;
/// 5. on macOS, Homebrew/MacPorts folders, because apps started from Finder don't inherit
///    the shell's `PATH`.
pub fn find_tool(env_var: &str, repo_root: &Path, stem: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env_var)
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
    {
        if p.is_file() {
            return Some(p);
        }
    }

    let name = exe_name(stem);
    let bundled = repo_root.join("scripts").join("ffmpeg");
    let mut dirs = vec![
        bundled.join(platform_tag()).join("bin"),
        bundled.join("bin"),
    ];
    if let Some(path_var) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path_var));
    }
    if cfg!(target_os = "macos") {
        dirs.extend(
            ["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"]
                .iter()
                .map(PathBuf::from),
        );
    }

    dirs.into_iter()
        .map(|d| d.join(&name))
        .find(|candidate| candidate.is_file())
}

/// A `Command` for `bin` that never flashes a console window when the GUI spawns it
/// (`CREATE_NO_WINDOW` on Windows; a plain command elsewhere).
pub fn hidden_command(bin: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_override_wins() {
        let dir = std::env::temp_dir().join(format!("swapface-tools-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join(exe_name("fake-tool"));
        std::fs::write(&fake, b"").unwrap();
        // A unique variable name, so parallel tests can't interfere.
        let var = format!("SWAPFACE_TEST_TOOL_{}", std::process::id());
        // SAFETY: the variable is unique to this test.
        unsafe { std::env::set_var(&var, &fake) };
        assert_eq!(
            find_tool(&var, Path::new("does-not-exist"), "fake-tool"),
            Some(fake)
        );
        unsafe { std::env::remove_var(&var) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundled_platform_folder_is_found() {
        let root = std::env::temp_dir().join(format!("swapface-tools-root-{}", std::process::id()));
        let bin = root
            .join("scripts")
            .join("ffmpeg")
            .join(platform_tag())
            .join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let tool = bin.join(exe_name("swapface-bundled-probe"));
        std::fs::write(&tool, b"").unwrap();
        assert_eq!(
            find_tool(
                "SWAPFACE_UNSET_VAR_FOR_TEST",
                &root,
                "swapface-bundled-probe"
            ),
            Some(tool)
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
