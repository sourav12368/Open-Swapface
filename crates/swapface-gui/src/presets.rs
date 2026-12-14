use std::path::{Path, PathBuf};

use swapface_core::{
    BlendMode, ColorTransferMode, MaskMode, ModelItem, ModelRole, ProfileName, SwapMode, SwapParams,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookPresetId {
    Natural,
    Studio,
    Glam,
    Cinema,
}

#[derive(Clone, Copy, Debug)]
pub struct LookPresetDef {
    pub id: LookPresetId,
    pub label: &'static str,
    pub subtitle: &'static str,
}

pub const LOOK_PRESETS: &[LookPresetDef] = &[
    LookPresetDef {
        id: LookPresetId::Natural,
        label: "Natural",
        subtitle: "True-to-life face & hair swap with crisp detail",
    },
    LookPresetDef {
        id: LookPresetId::Studio,
        label: "Portrait Studio",
        subtitle: "Sharper eyes & skin with soft warm glow",
    },
    LookPresetDef {
        id: LookPresetId::Glam,
        label: "Glam Polish",
        subtitle: "Camera-ready skin, brighter eyes & soft blush",
    },
    LookPresetDef {
        id: LookPresetId::Cinema,
        label: "Movie Mood",
        subtitle: "Rich film lighting & natural scene shadows",
    },
];

pub fn apply_look_preset(preset: LookPresetId) -> SwapParams {
    let mut p = SwapParams::default();
    p.swap_mode = SwapMode::FullSwap;
    p.include_hair = true;
    p.hair_blend_strength = 0.92;
    p.face_structure_strength = 0.35;
    p.expression_mimic_strength = 0.90;
    p.portrait_head_follow = 0.80;
    p.mask_mode = MaskMode::Fused;
    p.mask_feather = 0.18;
    p.occlusion_enabled = true;
    p.blend_mode = BlendMode::Laplacian;
    p.color_transfer_mode = ColorTransferMode::SpatialLab;
    p.color_match = true;
    p.hold_lost_face = true;
    p.face_detection_threshold = 0.42;
    p.face_tracking_smoothing = 0.72;
    p.restorer_detail_boost = 0.55;

    match preset {
        LookPresetId::Natural => p,
        LookPresetId::Studio => {
            p.restoration_enabled = true;
            p.restoration_strength = 0.62;
            p.beauty_smooth = 0.25;
            p.beauty_brighten = 0.20;
            p.beauty_whiten = 0.20;
            p.beauty_sharpness = 0.15;
            p.look_filter = Some("warm".to_string());
            p
        }
        LookPresetId::Glam => {
            p.restoration_enabled = true;
            p.restoration_strength = 0.65;
            p.beauty_smooth = 0.45;
            p.beauty_brighten = 0.35;
            p.beauty_thin_face = 0.18;
            p.beauty_big_eye = 0.12;
            p.beauty_whiten = 0.35;
            p.beauty_lip_tint = 0.30;
            p.beauty_blusher = 0.20;
            p.beauty_sharpness = 0.20;
            p.look_filter = Some("warm".to_string());
            p
        }
        LookPresetId::Cinema => {
            p.restoration_enabled = true;
            p.restoration_strength = 0.55;
            p.beauty_smooth = 0.15;
            p.beauty_brighten = 0.05;
            p.look_filter = Some("cinema".to_string());
            p
        }
    }
}

pub struct SwapStyleCard {
    pub mode: SwapMode,
    pub title: &'static str,
    pub badge: Option<&'static str>,
    pub desc: &'static str,
}

pub const SWAP_STYLE_CARDS: &[SwapStyleCard] = &[
    SwapStyleCard {
        mode: SwapMode::FullSwap,
        title: "Full Face & Hair",
        badge: Some("Best All-Around"),
        desc: "Replaces face, head shape & hair while copying live expressions",
    },
    SwapStyleCard {
        mode: SwapMode::PortraitMimic,
        title: "Talking Portrait",
        badge: None,
        desc: "Animates a portrait with natural blinking, smiles & head turns",
    },
    SwapStyleCard {
        mode: SwapMode::Natural,
        title: "Simple & Fast",
        badge: None,
        desc: "Light, speedy face swap that keeps the original hair & head shape",
    },
];

pub const LOOK_FILTER_OPTIONS: &[(&str, &str)] = &[
    ("natural", "Natural"),
    ("warm", "Warm Glow"),
    ("cinema", "Cinema"),
    ("noir", "Classic B&W"),
];

pub struct CutoutShapeOption {
    pub mode: MaskMode,
    pub label: &'static str,
    pub hint: &'static str,
}

pub const CUTOUT_SHAPE_OPTIONS: &[CutoutShapeOption] = &[
    CutoutShapeOption {
        mode: MaskMode::Auto,
        label: "Automatic (Best)",
        hint: "Picks the smartest cutout for each face",
    },
    CutoutShapeOption {
        mode: MaskMode::Fused,
        label: "Full Protection + Hair",
        hint: "Guards glasses, hands & hair edges",
    },
    CutoutShapeOption {
        mode: MaskMode::Xseg,
        label: "Glasses & Hands Shield",
        hint: "Focuses on keeping objects in front visible",
    },
    CutoutShapeOption {
        mode: MaskMode::Bisenet,
        label: "Clean Face & Hair Outline",
        hint: "Traces skin and hairline smoothly",
    },
    CutoutShapeOption {
        mode: MaskMode::Ellipse,
        label: "Simple Oval Cutout",
        hint: "Classic quick oval cutout",
    },
];

pub const BLEND_STYLE_OPTIONS: &[(BlendMode, &str, &str)] = &[
    (
        BlendMode::Laplacian,
        "Seamless Natural Blend (Recommended)",
        "Matches skin texture smoothly so edges disappear",
    ),
    (
        BlendMode::Alpha,
        "Simple Soft Fade",
        "Lighter, faster soft edge around the face",
    ),
];

pub const COLOR_STYLE_OPTIONS: &[(ColorTransferMode, &str, &str)] = &[
    (
        ColorTransferMode::SpatialLab,
        "Smart Room Light & Shadows (Recommended)",
        "Great when side light, neon, or colored lamps hit one cheek",
    ),
    (
        ColorTransferMode::Lab,
        "Balanced Skin Tone",
        "Matches overall lighting and skin warmth naturally",
    ),
    (
        ColorTransferMode::Rct,
        "Quick Natural Match",
        "Fast color balance for bright, even lighting",
    ),
    (
        ColorTransferMode::None,
        "Off (Keep Chosen Face Colors)",
        "Keeps original face tones unchanged",
    ),
];

pub struct SpeedProfileCard {
    pub profile: ProfileName,
    pub title: &'static str,
    pub subtitle: &'static str,
    pub detail: &'static str,
}

pub const SPEED_PROFILE_CARDS: &[SpeedProfileCard] = &[
    SpeedProfileCard {
        profile: ProfileName::Eco,
        title: "Cool & Quiet",
        subtitle: "Saves battery · keeps fans quiet",
        detail: "Best for laptops unplugged or long background sessions.",
    },
    SpeedProfileCard {
        profile: ProfileName::Balanced,
        title: "Balanced (Recommended)",
        subtitle: "Great mix of speed & sharp quality",
        detail: "Smooth live camera and fast video saving on most computers.",
    },
    SpeedProfileCard {
        profile: ProfileName::Turbo,
        title: "Maximum Speed",
        subtitle: "Fastest possible frame rate",
        detail: "Best when plugged into wall power and wanting top live speed.",
    },
];

pub fn profile_short_label(profile: ProfileName) -> &'static str {
    match profile {
        ProfileName::Eco => "Cool & Quiet",
        ProfileName::Balanced => "Balanced",
        ProfileName::Turbo => "Maximum Speed",
    }
}

pub struct FeaturePackGroup {
    pub title: &'static str,
    pub description: &'static str,
    pub roles: &'static [ModelRole],
}

pub const FEATURE_PACK_GROUPS: &[FeaturePackGroup] = &[
    FeaturePackGroup {
        title: "Core Face Swapping",
        description: "Finds faces accurately and swaps them in photos, videos, and live camera.",
        roles: &[ModelRole::Detector, ModelRole::Recognizer, ModelRole::Swapper],
    },
    FeaturePackGroup {
        title: "HD Face Clarity & Sharpness",
        description: "Sharpens blurry photos and brings back crisp eyes and skin texture.",
        roles: &[ModelRole::Restorer],
    },
    FeaturePackGroup {
        title: "Glasses, Hair & Hands Shield",
        description: "Helps hands, bangs, microphones, and glasses stay cleanly in front of your face.",
        roles: &[ModelRole::Occlusion, ModelRole::Parser, ModelRole::Landmarker],
    },
    FeaturePackGroup {
        title: "Live Talking & Expressions",
        description: "Transfers natural smiling, eye blinking, mouth speech, and gentle head movement.",
        roles: &[
            ModelRole::PortraitFeature,
            ModelRole::PortraitMotion,
            ModelRole::PortraitGenerator,
            ModelRole::PortraitStitcher,
            ModelRole::PortraitEye,
            ModelRole::PortraitLip,
        ],
    },
];

pub fn get_friendly_model_info(item: &ModelItem) -> (String, String) {
    let base_id = item
        .id
        .trim_end_matches(".onnx")
        .trim_end_matches("_fp16")
        .trim_end_matches(".fp16");
    let is_fast_copy = item.id.ends_with("_fp16")
        || item.id.ends_with(".fp16")
        || item.filename.to_ascii_lowercase().contains(".fp16.");

    let base = match base_id {
        "scrfd_2.5g" | "scrfd_2_5g" => Some((
            "Everyday Face Finder",
            "Quickly finds faces in photos, videos, and live webcam.",
        )),
        "yoloface_8n" => Some((
            "Wide-Angle & Side-Turn Face Finder",
            "Helps spot turned heads or partially covered faces.",
        )),
        "det_10g" => Some((
            "High-Accuracy Group Face Finder",
            "Finds smaller faces cleanly in wide shots and group photos.",
        )),
        "arcface_w600k_r50" => Some((
            "Lookalike Identity Matcher",
            "Captures facial structure so the swapped face keeps true likeness.",
        )),
        "hyperswap_1a_256" => Some((
            "Main Face Swapper (High Detail)",
            "Sharp everyday face swap with clean skin and eye detail.",
        )),
        "inswapper_128" => Some((
            "Classic Face Swapper (Fast Mode)",
            "Extra-light backup face swapper for maximum speed.",
        )),
        "gfpgan_1.4" | "gfpgan_1_4" => Some((
            "HD Face Clarity Restorer",
            "Polishes blurry swaps so skin, eyes, and teeth look crisp.",
        )),
        "xseg_3" => Some((
            "Glasses & Hand Shield",
            "Keeps hands, cups, microphones, and glasses frames visible.",
        )),
        "bisenet_resnet_34" => Some((
            "Detailed Hair & Face Outline Guide",
            "Separates hair, eyebrows, lips, and skin cleanly.",
        )),
        "fan_68_5" => Some((
            "Quick Expression & Jaw Guide",
            "Fast 68-point facial contour guide for smooth motion.",
        )),
        "2dfan4" => Some((
            "High-Precision Expression & Landmark Guide",
            "Tracks mouth, eyes, nose, and jawline points accurately.",
        )),
        "live_portrait_feature_extractor" => Some((
            "Portrait Detail Reader",
            "Reads fine portrait texture for lifelike talking expressions.",
        )),
        "live_portrait_motion_extractor" => Some((
            "Smile & Head Motion Reader",
            "Follows smiles, head tilts, and eye movement naturally.",
        )),
        "live_portrait_generator" => Some((
            "Talking Expression Builder",
            "Builds smooth, natural facial animation from live movement.",
        )),
        "live_portrait_stitcher" => Some((
            "Seamless Portrait Blender",
            "Blends animated expressions cleanly onto the background.",
        )),
        "live_portrait_eye_retargeter" => Some((
            "Eye Blink & Gaze Helper",
            "Keeps eye blinking and looking direction natural.",
        )),
        "live_portrait_lip_retargeter" => Some((
            "Talking & Lip Sync Helper",
            "Keeps speaking and mouth shapes crisp and natural.",
        )),
        _ => None,
    };

    if let Some((title, summary)) = base {
        if is_fast_copy && base_id != "inswapper_128" {
            return (
                format!("{title} (Fast Copy)"),
                format!("{summary} Tuned for extra speed."),
            );
        }
        return (title.to_string(), summary.to_string());
    }

    let role_fallback = match item.role {
        ModelRole::Detector => ("Face Finder", "Locates every face in your photo, video, or webcam."),
        ModelRole::Recognizer => ("Face Identity Reader", "Captures unique facial traits for accurate matching."),
        ModelRole::Swapper => ("Face Swapper Engine", "Blends the chosen face naturally onto your target."),
        ModelRole::Restorer => ("HD Clarity Booster", "Sharpens soft details for crisp portraits."),
        ModelRole::Occlusion => ("Glasses & Hand Shield", "Keeps objects crossing in front of the face visible."),
        ModelRole::Parser => ("Hair & Edge Outline Helper", "Traces hairline, skin, and glasses cleanly."),
        ModelRole::Landmarker => ("Facial Point Tracker", "Keeps eyes, brows, and lips aligned during motion."),
        _ => ("Offline Studio Helper", "Runs locally on your device."),
    };
    (role_fallback.0.to_string(), role_fallback.1.to_string())
}

pub fn describe_face_sensitivity(threshold: f32) -> &'static str {
    if threshold <= 0.34 {
        "Very Easygoing (Spots blurry or turned faces)"
    } else if threshold <= 0.52 {
        "Balanced (Recommended)"
    } else {
        "Strict (Only super clear faces)"
    }
}

pub fn describe_tracking_steadiness(smoothing: f32) -> &'static str {
    if smoothing <= 0.30 {
        "Very Responsive (Instant follow)"
    } else if smoothing <= 0.72 {
        "Smooth & Natural (Recommended)"
    } else {
        "Ultra Steady (Minimizes camera jitter)"
    }
}

pub fn describe_video_quality_crf(crf: u32) -> &'static str {
    if crf <= 17 {
        "Best Picture (Larger file)"
    } else if crf <= 22 {
        "High Quality (Recommended)"
    } else if crf <= 26 {
        "Balanced"
    } else {
        "Compact File (Smaller size)"
    }
}

pub fn format_friendly_lut_name(name: &str) -> String {
    name.trim_end_matches(".cube")
        .replace(['_', '-'], " ")
        .trim()
        .to_string()
}

pub fn format_time_mmss(seconds: f64) -> String {
    let safe = seconds.max(0.0);
    let mins = (safe / 60.0).floor() as u64;
    let secs = safe - (mins as f64) * 60.0;
    format!("{mins:02}:{secs:04.1}")
}

/// Derive default swapped output path inside `output_dir` (preserving `.ts` -> `.ts`, else `.mp4`).
pub fn derive_swapped_output_path(input_path: &Path, output_dir: Option<&Path>) -> PathBuf {
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("video");
    let in_ext = input_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let out_ext = if in_ext == "ts" { "ts" } else { "mp4" };
    let filename = format!("{stem}_swapped.{out_ext}");
    match output_dir {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(filename),
        _ => input_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join(&filename))
            .unwrap_or_else(|| PathBuf::from(&filename)),
    }
}

/// Derive default swapped photo path inside `output_dir`.
pub fn derive_swapped_image_output_path(input_path: &Path, output_dir: Option<&Path>) -> PathBuf {
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("photo");
    let in_ext = input_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp"))
        .unwrap_or_else(|| "png".to_string());
    let filename = format!("{stem}_swapped.{in_ext}");
    match output_dir {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(filename),
        _ => input_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join(&filename))
            .unwrap_or_else(|| PathBuf::from(&filename)),
    }
}

pub const NVENC_PRESETS: &[(&str, &str)] = &[
    ("p1", "Fastest"),
    ("p2", "Fast"),
    ("p4", "Balanced"),
    ("p6", "High Quality"),
    ("p7", "Maximum Quality"),
];

pub const X264_PRESETS: &[(&str, &str)] = &[
    ("ultrafast", "Fastest"),
    ("veryfast", "Balanced"),
    ("fast", "Good"),
    ("medium", "High Quality"),
    ("slow", "Maximum Quality"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use swapface_core::SettingsStore;

    #[test]
    fn natural_preset_matches_hyperreal_defaults() {
        let p = apply_look_preset(LookPresetId::Natural);
        assert_eq!(p.swap_mode, SwapMode::FullSwap);
        assert_eq!(p.color_transfer_mode, ColorTransferMode::SpatialLab);
        assert!(p.hold_lost_face);
        assert!((p.face_structure_strength - 0.35).abs() < 1e-5);
        assert!(p.include_hair);
        assert!(p.restoration_enabled);
        assert_eq!(p.mask_mode, MaskMode::Fused);
        assert_eq!(p.blend_mode, BlendMode::Laplacian);
    }

    #[test]
    fn derive_swapped_output_path_preserves_ts_and_defaults_to_mp4() {
        let out_dir = Path::new("C:\\Users\\demo\\outputs");
        let ts_out = derive_swapped_output_path(Path::new("C:\\clips\\stream.ts"), Some(out_dir));
        assert_eq!(
            ts_out,
            PathBuf::from("C:\\Users\\demo\\outputs\\stream_swapped.ts")
        );

        let mp4_out = derive_swapped_output_path(Path::new("C:\\clips\\clip.mp4"), Some(out_dir));
        assert_eq!(
            mp4_out,
            PathBuf::from("C:\\Users\\demo\\outputs\\clip_swapped.mp4")
        );

        let mkv_out = derive_swapped_output_path(Path::new("C:\\clips\\movie.mkv"), Some(out_dir));
        assert_eq!(
            mkv_out,
            PathBuf::from("C:\\Users\\demo\\outputs\\movie_swapped.mp4")
        );
    }

    #[test]
    fn settings_store_roundtrip_without_window() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let temp_dir = std::env::temp_dir().join(format!("oswf_gui_settings_test_{stamp}"));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let store = SettingsStore::new(&temp_dir).unwrap();
        let mut settings = store.get();
        assert_eq!(settings.color_transfer_mode, ColorTransferMode::SpatialLab);
        assert!(settings.hold_lost_face);

        settings.nvenc_hq = false;
        settings.face_detection_threshold = 0.38;
        store.update(settings.clone()).unwrap();

        let reloaded = SettingsStore::new(&temp_dir).unwrap().get();
        assert!(!reloaded.nvenc_hq);
        assert!((reloaded.face_detection_threshold - 0.38).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
