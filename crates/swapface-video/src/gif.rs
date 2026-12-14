use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result};
use image::codecs::gif::GifDecoder;
use image::codecs::webp::WebPDecoder;
use image::{AnimationDecoder, Frame as AnimFrame};
use serde::{Deserialize, Serialize};

use crate::mux::stage_temp_path_in_output_dir;
use crate::probe::hidden_command;

/// Result metadata returned by `convert_gif_webp_to_mp4`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GifToMp4Result {
    pub output_path: PathBuf,
    pub frames: u64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
}

fn decode_animation_frames(input: &Path) -> Result<Vec<AnimFrame>> {
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "gif" {
        let f = File::open(input)
            .with_context(|| format!("Failed to open GIF {}", input.display()))?;
        let decoder = GifDecoder::new(BufReader::new(f))
            .with_context(|| format!("Failed to decode GIF {}", input.display()))?;
        let frames = decoder
            .into_frames()
            .collect_frames()
            .with_context(|| format!("Failed reading GIF frames from {}", input.display()))?;
        return Ok(frames);
    }

    if ext == "webp" {
        let f = File::open(input)
            .with_context(|| format!("Failed to open WebP {}", input.display()))?;
        let decoder = WebPDecoder::new(BufReader::new(f))
            .with_context(|| format!("Failed to decode WebP {}", input.display()))?;
        if decoder.has_animation() {
            let frames = decoder
                .into_frames()
                .collect_frames()
                .with_context(|| format!("Failed reading WebP frames from {}", input.display()))?;
            return Ok(frames);
        }
        let dyn_img = image::open(input)?;
        return Ok(vec![AnimFrame::new(dyn_img.to_rgba8())]);
    }

    // Fallback: try GIF -> WebP -> static image
    if let Ok(f) = File::open(input) {
        if let Ok(dec) = GifDecoder::new(BufReader::new(f)) {
            if let Ok(frames) = dec.into_frames().collect_frames() {
                if !frames.is_empty() {
                    return Ok(frames);
                }
            }
        }
    }
    if let Ok(f) = File::open(input) {
        if let Ok(dec) = WebPDecoder::new(BufReader::new(f)) {
            if dec.has_animation() {
                if let Ok(frames) = dec.into_frames().collect_frames() {
                    if !frames.is_empty() {
                        return Ok(frames);
                    }
                }
            }
        }
    }
    let dyn_img = image::open(input)
        .with_context(|| format!("Unsupported animated/image file {}", input.display()))?;
    Ok(vec![AnimFrame::new(dyn_img.to_rgba8())])
}

/// Convert an animated `.gif` or `.webp` into an H.264 `.mp4` atomically staged in `output`'s directory.
pub fn convert_gif_webp_to_mp4(
    input: &Path,
    output: Option<&Path>,
    ffmpeg: &Path,
) -> Result<GifToMp4Result> {
    if !input.is_file() {
        anyhow::bail!("Input GIF/WebP does not exist: {}", input.display());
    }
    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => input.with_extension("mp4"),
    };

    let frames = decode_animation_frames(input)?;
    if frames.is_empty() {
        anyhow::bail!("No frames decoded from {}", input.display());
    }

    let (raw_w, raw_h) = frames[0].buffer().dimensions();
    if raw_w == 0 || raw_h == 0 {
        anyhow::bail!("Invalid frame dimensions {}x{} in {}", raw_w, raw_h, input.display());
    }
    // H.264 yuv420p requires even dimensions.
    let out_w = (raw_w & !1).max(2);
    let out_h = (raw_h & !1).max(2);

    let mut total_delay_ms = 0.0f64;
    for fr in &frames {
        let (numer, denom) = fr.delay().numer_denom_ms();
        let ms = if denom > 0 {
            numer as f64 / denom as f64
        } else {
            0.0
        };
        total_delay_ms += if ms >= 10.0 { ms } else { 66.67 };
    }
    let mean_delay_ms = (total_delay_ms / frames.len() as f64).max(16.67);
    let fps = (1000.0 / mean_delay_ms).clamp(5.0, 60.0);

    let tmp_mp4 = stage_temp_path_in_output_dir(&out_path, "gif", "mp4")?;

    let encode_res = (|| -> Result<u64> {
        let mut child = hidden_command(ffmpeg)
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                &format!("{out_w}x{out_h}"),
                "-r",
                &format!("{fps:.4}"),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(&tmp_mp4)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn ffmpeg for GIF/WebP->MP4")?;

        let stdin = child.stdin.take().context("Encoder stdin missing")?;
        let stderr = child.stderr.take().context("Encoder stderr missing")?;
        let stderr_thread = std::thread::spawn(move || {
            let mut s = String::new();
            let mut r = BufReader::new(stderr);
            let _ = r.read_to_string(&mut s);
            s
        });

        let mut writer = BufWriter::new(stdin);
        let mut rgb_buf = vec![0u8; (out_w as usize) * (out_h as usize) * 3];
        let mut count = 0u64;

        for fr in &frames {
            let rgba = fr.buffer();
            let (fw, fh) = rgba.dimensions();
            let copy_w = fw.min(out_w) as usize;
            let copy_h = fh.min(out_h) as usize;
            rgb_buf.fill(0);
            let raw = rgba.as_raw();
            for y in 0..copy_h {
                for x in 0..copy_w {
                    let si = (y * fw as usize + x) * 4;
                    let di = (y * out_w as usize + x) * 3;
                    let a = raw[si + 3] as u16;
                    rgb_buf[di] = ((raw[si] as u16 * a) / 255) as u8;
                    rgb_buf[di + 1] = ((raw[si + 1] as u16 * a) / 255) as u8;
                    rgb_buf[di + 2] = ((raw[si + 2] as u16 * a) / 255) as u8;
                }
            }
            writer.write_all(&rgb_buf)?;
            count += 1;
        }
        writer.flush()?;
        drop(writer);

        let status = child.wait()?;
        let stderr_txt = stderr_thread.join().unwrap_or_default();
        if !status.success() {
            anyhow::bail!("GIF->MP4 ffmpeg failed: {}", stderr_txt.trim());
        }

        if !tmp_mp4.is_file() || fs::metadata(&tmp_mp4).map(|m| m.len()).unwrap_or(0) == 0 {
            anyhow::bail!("GIF->MP4 produced empty file at {}", tmp_mp4.display());
        }

        fs::rename(&tmp_mp4, &out_path).with_context(|| {
            format!(
                "Atomic rename failed from {} to {}",
                tmp_mp4.display(),
                out_path.display()
            )
        })?;
        Ok(count)
    })();

    let written_frames = match encode_res {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_file(&tmp_mp4);
            return Err(e);
        }
    };

    Ok(GifToMp4Result {
        output_path: out_path,
        frames: written_frames,
        width: out_w,
        height: out_h,
        fps,
        duration_s: written_frames as f64 / fps,
    })
}
