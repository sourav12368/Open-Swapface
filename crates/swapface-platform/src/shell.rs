//! Opening files with the default app and revealing them in the file manager.

use std::path::Path;
#[cfg(not(windows))]
use std::process::Command;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenPathResult {
    Opened,
    /// The OS has no default app for this file type (common for `.ts` on Windows).
    NoAssociation {
        ext: String,
        message: String,
    },
    Failed(String),
}

fn ext_label(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_else(|| "this".to_string())
}

/// Open `path` with the OS default application.
///
/// * Windows: `ShellExecuteW` with the `open` verb, so a missing association is reported
///   precisely (`SE_ERR_NOASSOC`).
/// * macOS: `open <path>`.
/// * Linux and others: `xdg-open <path>`.
pub fn open_path(path: &Path) -> OpenPathResult {
    if !path.exists() {
        return OpenPathResult::Failed(format!("File does not exist: {}", path.display()));
    }

    #[cfg(windows)]
    {
        open_path_windows(path)
    }

    #[cfg(not(windows))]
    {
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        match spawn_detached(Command::new(opener).arg(path)) {
            Ok(()) => OpenPathResult::Opened,
            Err(e) => OpenPathResult::Failed(format!(
                "Couldn't open {} with {opener}: {e} — use Show in Folder instead.",
                path.display()
            )),
        }
    }
}

#[cfg(windows)]
fn open_path_windows(path: &Path) -> OpenPathResult {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let wide =
        |s: &std::ffi::OsStr| -> Vec<u16> { s.encode_wide().chain(std::iter::once(0)).collect() };
    let verb = wide(std::ffi::OsStr::new("open"));
    let file = wide(path.as_os_str());

    // SAFETY: `verb` and `file` are valid NUL-terminated UTF-16 strings for the call's duration.
    let hinst = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    let code = hinst as isize;
    if code > 32 {
        return OpenPathResult::Opened;
    }

    let ext = ext_label(path);
    // 31 = SE_ERR_NOASSOC. MPEG-TS files usually have no default player on Windows.
    if code == 31 || matches!(ext.as_str(), ".ts" | ".m2ts" | ".mts") {
        return OpenPathResult::NoAssociation {
            message: format!(
                "Windows doesn't have a default player for {ext} files — click Show in Folder to open it in VLC or your player."
            ),
            ext,
        };
    }

    OpenPathResult::Failed(format!(
        "Windows couldn't open {} (ShellExecuteW code {code}) — click Show in Folder instead.",
        path.display()
    ))
}

/// Show `path` in the file manager: select the file where the OS supports it, otherwise open
/// its folder. A directory is opened directly.
///
/// * Windows: `explorer.exe /select,<path>`.
/// * macOS: `open -R <path>` (Finder selects it).
/// * Linux and others: `xdg-open <folder>`.
pub fn reveal_path(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::process::Command;
        let mut cmd = Command::new("explorer.exe");
        if path.is_dir() {
            cmd.arg(path);
        } else {
            cmd.arg(format!("/select,{}", path.display()));
        }
        cmd.spawn()
            .map(|_| ())
            .map_err(|e| format!("Failed to open Explorer: {e}"))
    }

    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("open");
        if path.is_dir() {
            cmd.arg(path);
        } else {
            cmd.arg("-R").arg(path);
        }
        spawn_detached(&mut cmd).map_err(|e| format!("Failed to open Finder: {e}"))
    }

    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let target = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        spawn_detached(Command::new("xdg-open").arg(target))
            .map_err(|e| format!("Failed to open folder: {e}"))
    }
}

/// Spawn and reap the child on a background thread, so no zombie process is left behind.
#[cfg(not(windows))]
fn spawn_detached(cmd: &mut Command) -> std::io::Result<()> {
    let mut child = cmd.spawn()?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_reported_without_spawning() {
        let r = open_path(Path::new("definitely/not/here.mp4"));
        assert!(matches!(r, OpenPathResult::Failed(_)));
    }

    #[test]
    fn ext_label_lowercases() {
        assert_eq!(ext_label(Path::new("a/B.TS")), ".ts");
        assert_eq!(ext_label(Path::new("a/noext")), "this");
    }
}
