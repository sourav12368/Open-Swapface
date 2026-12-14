use std::collections::BTreeSet;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Helper to configure a `Command` so Windows GUI apps never flash a console window.
pub(crate) fn hidden_command(bin: &Path) -> Command {
    let mut cmd = Command::new(bin);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Returns `true` if `path` has an MPEG-TS container extension (`.ts`, `.m2ts`, `.mts`).
pub fn is_ts_container(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "ts" | "m2ts" | "mts"
    )
}

/// Returns `true` if `path` has an MP4/MOV family container extension (`.mp4`, `.m4v`, `.mov`).
pub fn is_mp4_mov_container(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "m4v" | "mov"
    )
}

/// Probed metadata for an input or output video container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub total_frames: u64,
    pub duration_s: f64,
    pub codec_name: String,
    pub has_audio: bool,
    pub audio_codec: Option<String>,
    pub rotation: i32,
    pub is_interlaced: bool,
    pub start_time_s: f64,
}

fn parse_rational(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if s.is_empty() || s == "0/0" || s == "N/A" {
        return None;
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num: f64 = num_s.trim().parse().ok()?;
        let den: f64 = den_s.trim().parse().ok()?;
        if den > 0.0 && num > 0.0 && (num / den).is_finite() {
            return Some(num / den);
        }
        return None;
    }
    let val: f64 = s.parse().ok()?;
    if val > 0.0 && val.is_finite() {
        Some(val)
    } else {
        None
    }
}

fn parse_f64_field(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t == "N/A" {
                None
            } else {
                t.parse::<f64>().ok().filter(|x| x.is_finite())
            }
        }
        _ => None,
    }
}

fn parse_u64_field(v: Option<&Value>) -> Option<u64> {
    match v? {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t == "N/A" {
                None
            } else {
                t.parse::<u64>().ok()
            }
        }
        _ => None,
    }
}

fn parse_i32_field(v: Option<&Value>) -> Option<i32> {
    match v? {
        Value::Number(n) => n.as_i64().map(|x| x as i32),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() || t == "N/A" {
                None
            } else {
                t.parse::<f64>().ok().map(|x| x.round() as i32)
            }
        }
        _ => None,
    }
}

fn extract_rotation(v_stream: &Value) -> i32 {
    if let Some(rot) = parse_i32_field(v_stream.get("tags").and_then(|t| t.get("rotate"))) {
        return rot;
    }
    if let Some(side_data) = v_stream.get("side_data_list").and_then(|s| s.as_array()) {
        for item in side_data {
            if let Some(rot) = parse_i32_field(item.get("rotation")) {
                return rot;
            }
        }
    }
    0
}

/// Probe container & stream metadata via `ffprobe` (`-probesize 50000000 -analyzeduration 10000000`,
/// plus `-count_packets` for `.ts/.m2ts/.mts`).
pub fn probe_video_info(ffprobe: &Path, input: &Path) -> Result<VideoInfo> {
    if !input.is_file() {
        anyhow::bail!("Video file does not exist: {}", input.display());
    }

    let mut cmd = hidden_command(ffprobe);
    cmd.args([
        "-v",
        "error",
        "-probesize",
        "50000000",
        "-analyzeduration",
        "10000000",
    ]);
    if is_ts_container(input) {
        cmd.arg("-count_packets");
    }
    cmd.args(["-show_format", "-show_streams", "-of", "json"])
        .arg(input)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = cmd
        .output()
        .with_context(|| format!("Failed to spawn ffprobe at {}", ffprobe.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "ffprobe failed for {} (exit {:?}): {}",
            input.display(),
            output.status.code(),
            stderr.trim()
        );
    }

    let root: Value = serde_json::from_slice(&output.stdout)
        .with_context(|| format!("Failed to parse ffprobe JSON for {}", input.display()))?;
    let streams = root
        .get("streams")
        .and_then(|s| s.as_array())
        .context("ffprobe JSON missing 'streams' array")?;

    let v_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"))
        .with_context(|| format!("No video stream found in {}", input.display()))?;
    let a_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let width = parse_u64_field(v_stream.get("width")).unwrap_or(0) as u32;
    let height = parse_u64_field(v_stream.get("height")).unwrap_or(0) as u32;
    if width == 0 || height == 0 {
        anyhow::bail!("Invalid video dimensions {}x{} in {}", width, height, input.display());
    }

    let avg_fps = parse_rational(v_stream.get("avg_frame_rate").and_then(|v| v.as_str()));
    let r_fps = parse_rational(v_stream.get("r_frame_rate").and_then(|v| v.as_str()));
    let fps = avg_fps
        .or(r_fps)
        .unwrap_or(30.0)
        .clamp(1.0, 240.0);

    let stream_dur = parse_f64_field(v_stream.get("duration")).filter(|&d| d > 0.0);
    let format_dur = parse_f64_field(root.get("format").and_then(|f| f.get("duration")))
        .filter(|&d| d > 0.0);
    let mut duration_s = stream_dur.or(format_dur).unwrap_or(0.0);

    let nb_read_packets = parse_u64_field(v_stream.get("nb_read_packets")).filter(|&n| n > 0);
    let nb_frames = parse_u64_field(v_stream.get("nb_frames")).filter(|&n| n > 0);

    let total_frames = if let Some(n) = nb_read_packets {
        n
    } else if let Some(n) = nb_frames {
        n
    } else if duration_s > 0.0 {
        (duration_s * fps).round().max(1.0) as u64
    } else {
        0
    };

    if duration_s <= 0.0 && total_frames > 0 && fps > 0.0 {
        duration_s = total_frames as f64 / fps;
    }

    let codec_name = v_stream
        .get("codec_name")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let has_audio = a_stream.is_some();
    let audio_codec = a_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let rotation = extract_rotation(v_stream);

    let field_order = v_stream
        .get("field_order")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_interlaced = matches!(field_order.as_str(), "tt" | "bb" | "tb" | "bt");

    let start_time_s = parse_f64_field(v_stream.get("start_time"))
        .or_else(|| parse_f64_field(root.get("format").and_then(|f| f.get("start_time"))))
        .unwrap_or(0.0);

    Ok(VideoInfo {
        width,
        height,
        fps,
        total_frames,
        duration_s,
        codec_name,
        has_audio,
        audio_codec,
        rotation,
        is_interlaced,
        start_time_s,
    })
}

/// Probe whether `h264_nvenc` (with AQ) and `h264_cuvid` are functional in this FFmpeg build + GPU.
/// Returns `(nvenc_h264, nvdec_h264)`.
pub fn probe_hardware_ffmpeg(ffmpeg: &Path, ffprobe: &Path) -> (bool, bool) {
    if !ffmpeg.is_file() || !ffprobe.is_file() {
        return (false, false);
    }

    // Test NVENC with AQ flags at >= 256x256 (NVENC rejects tiny frames < 145x49).
    let nvenc_aq = hidden_command(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x256:d=0.05",
            "-frames:v",
            "1",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "21",
            "-rc-lookahead",
            "20",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    let nvenc_ok = if nvenc_aq {
        true
    } else {
        hidden_command(ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=256x256:d=0.05",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-f",
                "null",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };

    let has_cuvid = hidden_command(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-decoders"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout).contains("h264_cuvid")
        })
        .unwrap_or(false);

    let has_cuda_hwaccel = hidden_command(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-hwaccels"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .any(|l| l.trim() == "cuda")
        })
        .unwrap_or(false);

    let nvdec_ok = has_cuvid && has_cuda_hwaccel && swapface_core::get_vram_total_mb(0).is_some();

    (nvenc_ok, nvdec_ok)
}

/// Read-only Windows registry probe for registered virtual camera DirectShow filters / CLSIDs.
pub fn probe_virtual_cameras() -> Vec<String> {
    #[cfg(not(windows))]
    {
        Vec::new()
    }

    #[cfg(windows)]
    {
        use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ};
        use winreg::RegKey;

        let mut found = BTreeSet::new();

        const KNOWN_VIRTUAL_TOKENS: &[&str] = &[
            "obs",
            "virtual",
            "nvidia broadcast",
            "snap camera",
            "manycam",
            "splitcam",
            "xsplit",
            "droidcam",
            "iriun",
            "epoccam",
            "camo",
            "ndi",
            "youcam",
            "altercam",
        ];

        let instance_paths = [
            (
                HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Classes\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance",
            ),
            (
                HKEY_LOCAL_MACHINE,
                r"SOFTWARE\WOW6432Node\Classes\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance",
            ),
            (
                HKEY_CURRENT_USER,
                r"Software\Classes\CLSID\{860BB310-5D01-11d0-BD3B-00A0C911CE86}\Instance",
            ),
        ];

        for (hive, subkey_path) in instance_paths {
            let root = RegKey::predef(hive);
            if let Ok(inst_key) = root.open_subkey_with_flags(subkey_path, KEY_READ) {
                for name in inst_key.enum_keys().flatten() {
                    if let Ok(dev_key) = inst_key.open_subkey_with_flags(&name, KEY_READ) {
                        if let Ok(friendly) = dev_key.get_value::<String, _>("FriendlyName") {
                            let lower = friendly.to_ascii_lowercase();
                            if KNOWN_VIRTUAL_TOKENS.iter().any(|tok| lower.contains(tok)) {
                                found.insert(friendly.trim().to_string());
                            }
                        }
                    }
                }
            }
        }

        // Direct CLSID checks for OBS Virtual Camera / OBS-Camera COM registrations
        let clsid_checks = [
            (
                r"SOFTWARE\Classes\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
                "OBS Virtual Camera",
            ),
            (
                r"SOFTWARE\Classes\CLSID\{27B05C2D-93DC-474A-A5DA-9BBA34857380}",
                "OBS-Camera",
            ),
        ];
        let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
        for (clsid_path, fallback_label) in clsid_checks {
            if let Ok(k) = hklm.open_subkey_with_flags(clsid_path, KEY_READ) {
                let label = k
                    .get_value::<String, _>("")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| fallback_label.to_string());
                found.insert(label);
            }
        }

        found.into_iter().collect()
    }
}
