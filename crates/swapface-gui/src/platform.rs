use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenPathResult {
    Opened,
    NoAssociation { ext: String, message: String },
    Failed(String),
}

/// Open a saved file with the OS default application via Win32 `ShellExecuteW` (`open` verb).
/// If `ShellExecuteW` returns `<= 32` (such as `SE_ERR_NOASSOC` = 31 for `.ts`), returns a clear
/// plain-English notice so the UI can guide the user to click `Show in Folder`.
pub fn open_path_with_shell(path: &Path) -> OpenPathResult {
    if !path.exists() {
        return OpenPathResult::Failed(format!("File does not exist: {}", path.display()));
    }

    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

        let verb: Vec<u16> = OsStr::new("open")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let file: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        // SAFETY: `verb` and `file` are valid NUL-terminated UTF-16 strings.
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

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| format!(".{}", s.to_ascii_lowercase()))
            .unwrap_or_else(|| "this".to_string());

        // 31 = SE_ERR_NOASSOC, 2 = ERROR_FILE_NOT_FOUND, 3 = ERROR_PATH_NOT_FOUND
        if code == 31 || ext == ".ts" || ext == ".m2ts" || ext == ".mts" {
            return OpenPathResult::NoAssociation {
                ext: ext.clone(),
                message: format!(
                    "Windows doesn't have a default player for {ext} files — click Show in Folder to open it in VLC or your player."
                ),
            };
        }

        OpenPathResult::Failed(format!(
            "Windows couldn't open {} (ShellExecuteW code {code}) — click Show in Folder instead.",
            path.display()
        ))
    }

    #[cfg(not(windows))]
    {
        match Command::new("xdg-open").arg(path).spawn() {
            Ok(_) => OpenPathResult::Opened,
            Err(e) => OpenPathResult::Failed(format!("Failed to open file: {e}")),
        }
    }
}

/// Reveal `path` in Windows File Explorer (`explorer.exe /select,"<path>"`), or open folder if it's a directory.
pub fn reveal_in_explorer(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if path.is_dir() {
            Command::new("explorer.exe")
                .arg(path)
                .spawn()
                .map_err(|e| format!("Failed to open folder in Explorer: {e}"))?;
        } else {
            let select_arg = format!("/select,{}", path.display());
            Command::new("explorer.exe")
                .arg(select_arg)
                .spawn()
                .map_err(|e| format!("Failed to reveal file in Explorer: {e}"))?;
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        let target = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map_err(|e| format!("Failed to open folder: {e}"))?;
        Ok(())
    }
}

/// Pure-Rust base64 decoder for legacy `gallery.json` `thumbnail_b64` previews.
pub fn decode_base64_bytes(input: &str) -> Option<Vec<u8>> {
    let trimmed = input
        .trim()
        .strip_prefix("data:image/jpeg;base64,")
        .or_else(|| input.trim().strip_prefix("data:image/png;base64,"))
        .unwrap_or_else(|| input.trim());
    if trimmed.is_empty() {
        return None;
    }

    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let bytes: Vec<u8> = trimmed
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if bytes.len() % 4 != 0 {
        return None;
    }

    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = if chunk[2] == b'=' { 0 } else { val(chunk[2])? };
        let d = if chunk[3] == b'=' { 0 } else { val(chunk[3])? };

        let triple = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6) | (d as u32);
        out.push(((triple >> 16) & 0xff) as u8);
        if chunk[2] != b'=' {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if chunk[3] != b'=' {
            out.push((triple & 0xff) as u8);
        }
    }
    Some(out)
}

/// Decode encoded image bytes (JPEG/PNG) into RGBA `(width, height, rgba)`.
pub fn decode_encoded_image_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((w, h, rgba.into_raw()))
}

pub fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((rgb.len() / 3) * 4);
    for px in rgb.chunks_exact(3) {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
        out.push(255);
    }
    out
}

pub fn color_image_from_rgba(w: usize, h: usize, rgba: &[u8]) -> egui::ColorImage {
    egui::ColorImage::from_rgba_unmultiplied([w, h], rgba)
}

pub fn color_image_from_rgb(w: usize, h: usize, rgb: &[u8]) -> egui::ColorImage {
    egui::ColorImage::from_rgb([w, h], rgb)
}
