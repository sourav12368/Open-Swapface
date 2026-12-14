use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

use swapface_core::VideoSwapOptions;

use crate::probe::{hidden_command, is_mp4_mov_container, is_ts_container, VideoInfo};

/// Selected FFmpeg video encoder configuration after preflight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderChoice {
    pub codec: String,
    pub preset: String,
    pub use_aq: bool,
    pub is_nvenc: bool,
}

fn map_preset_to_x264(preset: &str) -> String {
    match preset.trim().to_ascii_lowercase().as_str() {
        "p1" => "ultrafast".to_string(),
        "p2" => "superfast".to_string(),
        "p3" => "veryfast".to_string(),
        "p4" => "faster".to_string(),
        "p5" => "fast".to_string(),
        "p6" => "medium".to_string(),
        "p7" => "slow".to_string(),
        "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" | "medium" | "slow"
        | "slower" | "veryslow" => preset.trim().to_ascii_lowercase(),
        _ => "veryfast".to_string(),
    }
}

fn sanitize_nvenc_preset(preset: &str) -> String {
    match preset.trim().to_ascii_lowercase().as_str() {
        "p1" | "p2" | "p3" | "p4" | "p5" | "p6" | "p7" => preset.trim().to_ascii_lowercase(),
        "ultrafast" => "p1".to_string(),
        "superfast" => "p2".to_string(),
        "veryfast" | "faster" => "p4".to_string(),
        "fast" | "medium" => "p5".to_string(),
        "slow" | "slower" | "veryslow" => "p6".to_string(),
        _ => "p4".to_string(),
    }
}

fn run_nvenc_preflight_probe(
    ffmpeg: &Path,
    preset: &str,
    cq: u32,
    with_aq: bool,
) -> bool {
    let mut cmd = hidden_command(ffmpeg);
    cmd.args([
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
        preset,
        "-rc",
        "vbr",
        "-cq",
        &cq.to_string(),
    ]);
    if with_aq {
        cmd.args([
            "-rc-lookahead",
            "20",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
        ]);
    }
    cmd.args(["-f", "null", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Preflight `h264_nvenc` (testing AQ flags `-rc-lookahead 20 -spatial-aq 1 -temporal-aq 1`,
/// then safe preset fallback) and fall back cleanly to `libx264` if unavailable.
pub fn preflight_video_encoder(
    ffmpeg: &Path,
    opts: &VideoSwapOptions,
    fallback_nvenc_preset: &str,
) -> EncoderChoice {
    let want_nvenc = opts.use_hw_encode
        && (opts.codec.trim().is_empty()
            || opts.codec.to_ascii_lowercase().contains("nvenc"));

    if want_nvenc {
        let raw_preset = if opts.preset.trim().is_empty() {
            fallback_nvenc_preset
        } else {
            opts.preset.as_str()
        };
        let nv_preset = sanitize_nvenc_preset(raw_preset);
        let cq = opts.cq_or_crf.clamp(10, 40);

        if opts.nvenc_hq && run_nvenc_preflight_probe(ffmpeg, &nv_preset, cq, true) {
            return EncoderChoice {
                codec: "h264_nvenc".to_string(),
                preset: nv_preset,
                use_aq: true,
                is_nvenc: true,
            };
        }

        if run_nvenc_preflight_probe(ffmpeg, &nv_preset, cq, false) {
            return EncoderChoice {
                codec: "h264_nvenc".to_string(),
                preset: nv_preset,
                use_aq: false,
                is_nvenc: true,
            };
        }

        if nv_preset != "p4" && run_nvenc_preflight_probe(ffmpeg, "p4", cq, false) {
            return EncoderChoice {
                codec: "h264_nvenc".to_string(),
                preset: "p4".to_string(),
                use_aq: false,
                is_nvenc: true,
            };
        }
    }

    let x264_preset = map_preset_to_x264(&opts.preset);
    EncoderChoice {
        codec: "libx264".to_string(),
        preset: x264_preset,
        use_aq: false,
        is_nvenc: false,
    }
}

/// Generate a same-directory staging path inside `output_path.parent()` (NEVER `%TEMP%`).
pub fn stage_temp_path_in_output_dir(
    output_path: &Path,
    tag: &str,
    ext: &str,
) -> Result<PathBuf> {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create output directory {}", parent.display()))?;

    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let clean_ext = ext.trim_start_matches('.');
    Ok(parent.join(format!(".{stem}.oswf_{tag}_{pid}_{nanos}.{clean_ext}")))
}

/// Build FFmpeg input-seek / duration trim flags (`-ss` and `-t`).
pub fn compute_trim_window(opts: &VideoSwapOptions, duration_s: f64) -> (Option<f64>, Option<f64>) {
    let start = opts
        .trim_start_s
        .filter(|&s| s.is_finite() && s > 0.001);
    let start_val = start.unwrap_or(0.0);
    let dur = opts
        .trim_end_s
        .filter(|&e| e.is_finite() && e > start_val + 0.01)
        .map(|e| {
            let capped_end = if duration_s > 0.0 {
                e.min(duration_s + 0.5)
            } else {
                e
            };
            (capped_end - start_val).max(0.05)
        });
    (start, dur)
}

/// Build FFmpeg raw-video encoder arguments for writing video-only `tmp_video` (`bgr24` stdin -> H.264).
pub fn build_encode_args(
    width: u32,
    height: u32,
    fps: f64,
    encoder: &EncoderChoice,
    cq_or_crf: u32,
    tmp_video: &Path,
) -> Vec<String> {
    let mut args = vec![
        "-y".to_string(),
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "bgr24".to_string(),
        "-s:v".to_string(),
        format!("{width}x{height}"),
        "-r".to_string(),
        format!("{fps:.6}"),
        "-i".to_string(),
        "pipe:0".to_string(),
        "-an".to_string(),
        "-c:v".to_string(),
        encoder.codec.clone(),
    ];

    let q = cq_or_crf.clamp(10, 40).to_string();
    if encoder.is_nvenc {
        args.extend([
            "-preset".to_string(),
            encoder.preset.clone(),
            "-rc".to_string(),
            "vbr".to_string(),
            "-cq".to_string(),
            q,
            "-b:v".to_string(),
            "0".to_string(),
        ]);
        if encoder.use_aq {
            args.extend([
                "-rc-lookahead".to_string(),
                "20".to_string(),
                "-spatial-aq".to_string(),
                "1".to_string(),
                "-temporal-aq".to_string(),
                "1".to_string(),
            ]);
        }
    } else {
        args.extend([
            "-preset".to_string(),
            encoder.preset.clone(),
            "-crf".to_string(),
            q,
        ]);
    }

    args.extend([
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-r".to_string(),
        format!("{fps:.6}"),
        tmp_video.to_string_lossy().into_owned(),
    ]);
    args
}

/// Determines whether `-bsf:a aac_adtstoasc` must be applied for stream-copied audio muxing.
/// Strictly true ONLY when copying (`audio_copy == true`), source is `.ts/.m2ts/.mts`,
/// `audio_codec == "aac"`, and output is `.mp4/.m4v/.mov`.
pub fn should_apply_aac_adtstoasc(
    audio_copy: bool,
    source_input: &Path,
    audio_codec: Option<&str>,
    output_path: &Path,
) -> bool {
    audio_copy
        && is_ts_container(source_input)
        && audio_codec
            .map(|c| c.eq_ignore_ascii_case("aac"))
            .unwrap_or(false)
        && is_mp4_mov_container(output_path)
}

/// Mux `tmp_video` with optional audio from `source_input` into a same-dir temp container,
/// atomically `std::fs::rename` to `output_path`, and verify `is_file() && len > 0`.
pub fn finalize_and_mux(
    ffmpeg: &Path,
    tmp_video: &Path,
    source_input: &Path,
    output_path: &Path,
    info: &VideoInfo,
    opts: &VideoSwapOptions,
) -> Result<()> {
    if !tmp_video.is_file() {
        anyhow::bail!("Encoded temp video missing: {}", tmp_video.display());
    }

    let out_ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("mp4");
    let tmp_mux = stage_temp_path_in_output_dir(output_path, "mux", out_ext)?;
    let (trim_start, trim_dur) = compute_trim_window(opts, info.duration_s);

    let result = (|| -> Result<()> {
        let want_audio = opts.keep_audio && info.has_audio;
        let is_mp4_out = is_mp4_mov_container(output_path);

        if !want_audio {
            // Video-only remux into target container (and faststart if MP4/M4V/MOV).
            let mut cmd = hidden_command(ffmpeg);
            cmd.args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
            ])
            .arg(tmp_video)
            .args(["-map", "0:v:0", "-c:v", "copy", "-an"]);
            if is_mp4_out {
                cmd.args(["-movflags", "+faststart"]);
            }
            cmd.arg(&tmp_mux)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());

            let out = cmd.output().context("Failed to spawn ffmpeg for video-only finalize")?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                anyhow::bail!("ffmpeg video-only finalize failed: {}", err.trim());
            }
        } else {
            // Attempt 1: copy audio stream (`-c:a copy`), applying `-bsf:a aac_adtstoasc` ONLY
            // when source is TS + AAC + output is MP4/M4V/MOV.
            let run_mux = |copy_audio: bool| -> Result<(), String> {
                let mut cmd = hidden_command(ffmpeg);
                cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
                    .arg(tmp_video);

                if let Some(ss) = trim_start {
                    cmd.args(["-ss", &format!("{ss:.6}")]);
                }
                if let Some(dur) = trim_dur {
                    cmd.args(["-t", &format!("{dur:.6}")]);
                }
                cmd.arg("-i").arg(source_input);
                cmd.args(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]);

                if copy_audio {
                    cmd.args(["-c:a", "copy"]);
                    if should_apply_aac_adtstoasc(
                        true,
                        source_input,
                        info.audio_codec.as_deref(),
                        output_path,
                    ) {
                        cmd.args(["-bsf:a", "aac_adtstoasc"]);
                    }
                } else {
                    cmd.args(["-c:a", "aac", "-b:a", "192k"]);
                }

                cmd.arg("-shortest");
                if is_mp4_out {
                    cmd.args(["-movflags", "+faststart"]);
                }

                cmd.arg(&tmp_mux)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());

                let out = cmd.output().map_err(|e| e.to_string())?;
                if out.status.success()
                    && tmp_mux.is_file()
                    && fs::metadata(&tmp_mux).map(|m| m.len() > 0).unwrap_or(false)
                {
                    Ok(())
                } else {
                    Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
                }
            };

            if let Err(err1) = run_mux(true) {
                let _ = fs::remove_file(&tmp_mux);
                tracing::warn!("Audio stream copy mux failed ({err1}); retrying with AAC 192k transcode");
                if let Err(err2) = run_mux(false) {
                    anyhow::bail!(
                        "Audio mux failed on copy ({err1}) and AAC transcode fallback ({err2})"
                    );
                }
            }
        }

        if !tmp_mux.is_file() || fs::metadata(&tmp_mux).map(|m| m.len()).unwrap_or(0) == 0 {
            anyhow::bail!("Muxed output file is missing or empty at {}", tmp_mux.display());
        }

        fs::rename(&tmp_mux, output_path).with_context(|| {
            format!(
                "Atomic rename failed from {} to {}",
                tmp_mux.display(),
                output_path.display()
            )
        })?;

        if !output_path.is_file() || fs::metadata(output_path).map(|m| m.len()).unwrap_or(0) == 0 {
            anyhow::bail!(
                "Post-save verification failed for {}",
                output_path.display()
            );
        }

        Ok(())
    })();

    let _ = fs::remove_file(tmp_video);
    if result.is_err() {
        let _ = fs::remove_file(&tmp_mux);
    }
    result
}
