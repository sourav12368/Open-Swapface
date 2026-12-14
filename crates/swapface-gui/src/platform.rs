// Opening and revealing files is OS-specific; it lives in `swapface-platform`.
// The old names are kept so the UI modules read the same.
pub use swapface_platform::shell::{
    open_path as open_path_with_shell, reveal_path as reveal_in_explorer, OpenPathResult,
};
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
