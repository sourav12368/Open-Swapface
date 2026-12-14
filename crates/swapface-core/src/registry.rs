use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::AppConfig;
use crate::error::Result;
use crate::onnx_pb::{self, OnnxModelSummary};
use crate::schemas::{ModelItem, ModelRole};

/// Internal representation of a manifest, FP16-variant, or custom ONNX model.
#[derive(Clone, Debug)]
pub struct RegisteredModel {
    pub id: String,
    pub role: ModelRole,
    pub name: String,
    pub filename: String,
    pub path: PathBuf,
    pub sha256_expected: Option<String>,
    pub sha256_actual: Option<String>,
    pub verified: bool,
    pub present: bool,
    pub size_mb: f64,
    pub est_vram_mb: u32,
    pub precision: String,
    pub license_notice: String,
    pub expected_io: BTreeMap<String, serde_json::Value>,
    pub preprocess: BTreeMap<String, serde_json::Value>,
    pub aliases: Vec<String>,
    pub signature_valid: Option<bool>,
    pub validation_error: Option<String>,
    pub hash_mismatch: bool,
    pub in_manifest: bool,
}

impl RegisteredModel {
    pub fn fp16_safe(&self) -> bool {
        match self.preprocess.get("fp16_safe") {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::String(s)) => !s.trim().eq_ignore_ascii_case("false"),
            _ => true,
        }
    }

    pub fn can_optimize_fp16(&self) -> bool {
        let fname = self.filename.to_ascii_lowercase();
        self.present
            && self.signature_valid == Some(true)
            && self.precision == "fp32"
            && self.fp16_safe()
            && !fname.ends_with(".fp16.onnx")
            && !fname.ends_with("_fp16.onnx")
    }

    pub fn use_emap(&self) -> bool {
        match self.preprocess.get("use_emap") {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::String(s)) => s.trim().eq_ignore_ascii_case("true"),
            _ => false,
        }
    }

    pub fn to_schema(&self, loaded: bool) -> ModelItem {
        ModelItem {
            id: self.id.clone(),
            role: self.role,
            name: self.name.clone(),
            filename: self.filename.clone(),
            sha256_expected: self.sha256_expected.clone(),
            sha256_actual: self.sha256_actual.clone(),
            verified: self.verified,
            present: self.present,
            loaded,
            size_mb: self.size_mb,
            est_vram_mb: self.est_vram_mb,
            precision: self.precision.clone(),
            license_notice: self.license_notice.clone(),
            signature_valid: self.signature_valid,
            validation_error: self.validation_error.clone(),
            preprocess: self.preprocess.clone(),
            can_optimize_fp16: self.can_optimize_fp16(),
        }
    }
}

/// Stream-compute lowercase SHA-256 hex digest for a file without loading it all in memory.
pub fn compute_sha256(path: &Path) -> Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[derive(Debug, Deserialize)]
struct ManifestFile {
    #[serde(default)]
    models: Vec<ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    id: String,
    role: ModelRole,
    #[serde(default)]
    name: Option<String>,
    filename: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default = "default_est_vram")]
    est_vram_mb: u32,
    #[serde(default = "default_precision")]
    precision: String,
    #[serde(default)]
    license_notice: Option<String>,
    #[serde(default)]
    expected_io: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    preprocess: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct Fp16VariantsFile {
    #[serde(default)]
    variants: HashMap<String, Fp16VariantEntry>,
}

#[derive(Debug, Deserialize)]
struct Fp16VariantEntry {
    #[serde(default)]
    id: Option<String>,
    role: ModelRole,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default = "default_fp16_vram")]
    est_vram_mb: u32,
    #[serde(default)]
    license_notice: Option<String>,
    #[serde(default)]
    expected_io: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    preprocess: BTreeMap<String, serde_json::Value>,
}

fn default_est_vram() -> u32 {
    256
}

fn default_fp16_vram() -> u32 {
    350
}

fn default_precision() -> String {
    "fp32".to_string()
}

#[derive(Default)]
struct SignatureValidation {
    valid: bool,
    error: Option<String>,
    layout: Option<String>,
    input_hw: Option<[i64; 2]>,
    detected_precision: Option<String>,
}

fn json_usize(map: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<usize> {
    map.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

fn json_i64(map: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<i64> {
    map.get(key).and_then(|v| v.as_i64())
}

fn json_hw(map: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<[i64; 2]> {
    let arr = map.get(key)?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    Some([arr[0].as_i64()?, arr[1].as_i64()?])
}

fn validate_onnx_signature(
    path: &Path,
    role: ModelRole,
    expected_io: &BTreeMap<String, serde_json::Value>,
) -> SignatureValidation {
    let summary: OnnxModelSummary = match onnx_pb::inspect_onnx_file(path) {
        Ok(s) => s,
        Err(err) => {
            return SignatureValidation {
                valid: false,
                error: Some(format!("Failed to parse ONNX protobuf: {err}")),
                ..Default::default()
            };
        }
    };

    let default_min_inputs = match role {
        ModelRole::Swapper => 2,
        ModelRole::PortraitGenerator => 3,
        ModelRole::PortraitStitcher => 2,
        _ => 1,
    };
    let min_inputs = json_usize(expected_io, "min_inputs").unwrap_or(default_min_inputs);
    let min_outputs = json_usize(expected_io, "min_outputs").unwrap_or(1);

    if summary.inputs.len() < min_inputs {
        return SignatureValidation {
            valid: false,
            error: Some(format!(
                "Expected at least {min_inputs} graph inputs, found {}",
                summary.inputs.len()
            )),
            ..Default::default()
        };
    }
    if summary.outputs.len() < min_outputs {
        return SignatureValidation {
            valid: false,
            error: Some(format!(
                "Expected at least {min_outputs} graph outputs, found {}",
                summary.outputs.len()
            )),
            ..Default::default()
        };
    }

    let img_input = match role {
        ModelRole::Swapper => summary
            .inputs
            .iter()
            .find(|i| i.rank() == 4)
            .unwrap_or(&summary.inputs[0]),
        ModelRole::PortraitGenerator => summary
            .inputs
            .iter()
            .find(|i| i.rank() == 5)
            .unwrap_or(&summary.inputs[0]),
        _ => &summary.inputs[0],
    };

    let in_dims = img_input.concrete_dims();
    if let Some(val) = expected_io.get("input_rank") {
        if let Some(exp_rank) = val.as_u64() {
            if in_dims.len() != exp_rank as usize {
                return SignatureValidation {
                    valid: false,
                    error: Some(format!(
                        "Primary input '{}' rank {} != expected {}",
                        img_input.name,
                        in_dims.len(),
                        exp_rank
                    )),
                    ..Default::default()
                };
            }
        }
    } else {
        let allowed_ranks: &[usize] = match role {
            ModelRole::PortraitFeature | ModelRole::PortraitMotion => &[4],
            ModelRole::PortraitGenerator => &[5, 3],
            ModelRole::PortraitStitcher => &[3],
            ModelRole::PortraitEye | ModelRole::PortraitLip => &[2],
            ModelRole::Landmarker if in_dims.len() == 3 => &[3],
            _ => &[4],
        };
        if !allowed_ranks.contains(&in_dims.len()) {
            return SignatureValidation {
                valid: false,
                error: Some(format!(
                    "Primary input '{}' rank {} not in expected {:?}",
                    img_input.name,
                    in_dims.len(),
                    allowed_ranks
                )),
                ..Default::default()
            };
        }
    }

    let mut layout = None;
    let mut input_hw = None;

    if in_dims.len() == 4 {
        let (det_layout, ch_val, h_val, w_val) = if in_dims[1] == Some(3) {
            ("nchw", in_dims[1], in_dims[2], in_dims[3])
        } else if in_dims[3] == Some(3) {
            ("nhwc", in_dims[3], in_dims[1], in_dims[2])
        } else {
            ("nchw", in_dims[1], in_dims[2], in_dims[3])
        };
        layout = Some(det_layout.to_string());
        if let (Some(h), Some(w)) = (h_val, w_val) {
            input_hw = Some([h, w]);
        }

        let expected_ch = match expected_io.get("input_channels") {
            Some(serde_json::Value::Null) => None,
            Some(v) => v.as_i64(),
            None => Some(3),
        };
        if let (Some(exp_c), Some(got_c)) = (expected_ch, ch_val) {
            if got_c != exp_c {
                return SignatureValidation {
                    valid: false,
                    error: Some(format!(
                        "Primary input '{}' channels {got_c} != expected {exp_c}",
                        img_input.name
                    )),
                    ..Default::default()
                };
            }
        }

        if let Some([exp_h, exp_w]) = json_hw(expected_io, "input_hw") {
            if let Some(got_h) = h_val {
                if got_h != exp_h {
                    return SignatureValidation {
                        valid: false,
                        error: Some(format!(
                            "Primary input '{}' H={got_h} != expected {exp_h}",
                            img_input.name
                        )),
                        ..Default::default()
                    };
                }
            }
            if let Some(got_w) = w_val {
                if got_w != exp_w {
                    return SignatureValidation {
                        valid: false,
                        error: Some(format!(
                            "Primary input '{}' W={got_w} != expected {exp_w}",
                            img_input.name
                        )),
                        ..Default::default()
                    };
                }
            }
        }
    }

    let out0 = &summary.outputs[0];
    let out0_dims = out0.concrete_dims();
    if let Some(exp_out_rank) = json_usize(expected_io, "output_rank") {
        if out0_dims.len() != exp_out_rank {
            return SignatureValidation {
                valid: false,
                error: Some(format!(
                    "Primary output '{}' rank {} != expected {exp_out_rank}",
                    out0.name,
                    out0_dims.len(),
                )),
                ..Default::default()
            };
        }
    }

    if let Some(exp_dim) = json_i64(expected_io, "output_dim") {
        if let Some(Some(last_dim)) = out0_dims.last() {
            if *last_dim != exp_dim {
                return SignatureValidation {
                    valid: false,
                    error: Some(format!(
                        "Primary output dim {last_dim} != expected {exp_dim}"
                    )),
                    ..Default::default()
                };
            }
        }
    }

    if let Some([exp_oh, exp_ow]) = json_hw(expected_io, "output_hw") {
        if out0_dims.len() == 4 {
            let (oh, ow) = if out0_dims[3] == Some(3) {
                (out0_dims[1], out0_dims[2])
            } else {
                (out0_dims[2], out0_dims[3])
            };
            if let Some(h) = oh {
                if h != exp_oh {
                    return SignatureValidation {
                        valid: false,
                        error: Some(format!("Primary output H={h} != expected {exp_oh}")),
                        ..Default::default()
                    };
                }
            }
            if let Some(w) = ow {
                if w != exp_ow {
                    return SignatureValidation {
                        valid: false,
                        error: Some(format!("Primary output W={w} != expected {exp_ow}")),
                        ..Default::default()
                    };
                }
            }
        }
    }

    let detected_precision = summary.detect_precision("fp32");
    SignatureValidation {
        valid: true,
        error: None,
        layout,
        input_hw,
        detected_precision: Some(detected_precision),
    }
}

fn infer_custom_role(path: &Path) -> (ModelRole, String, u32) {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let precision = if fname.contains("fp16") || fname.contains("f16") {
        "fp16".to_string()
    } else {
        "fp32".to_string()
    };

    if fname.contains("feature_extractor") || fname.contains("portrait_feature") {
        return (ModelRole::PortraitFeature, precision, 140);
    }
    if fname.contains("motion_extractor") || fname.contains("portrait_motion") {
        return (ModelRole::PortraitMotion, precision, 420);
    }
    if fname.contains("live_portrait_generator") || fname.contains("portrait_generator") {
        return (ModelRole::PortraitGenerator, precision, 560);
    }
    if fname.contains("stitcher") {
        return (ModelRole::PortraitStitcher, precision, 48);
    }
    if fname.contains("eye_retarget") {
        return (ModelRole::PortraitEye, precision, 48);
    }
    if fname.contains("lip_retarget") {
        return (ModelRole::PortraitLip, precision, 48);
    }
    if ["scrfd", "yolo", "det_", "retina"]
        .iter()
        .any(|k| fname.contains(k))
    {
        return (ModelRole::Detector, precision, 140);
    }
    if ["arcface", "w600k", "rec", "glint"]
        .iter()
        .any(|k| fname.contains(k))
    {
        return (ModelRole::Recognizer, precision, 260);
    }
    if ["xseg", "occluder"].iter().any(|k| fname.contains(k)) {
        let vram = if precision == "fp16" { 130 } else { 220 };
        return (ModelRole::Occlusion, precision, vram);
    }
    if ["bisenet", "parser", "celeba"]
        .iter()
        .any(|k| fname.contains(k))
    {
        let vram = if precision == "fp16" { 160 } else { 280 };
        return (ModelRole::Parser, precision, vram);
    }
    if ["fan", "2dfan", "landmark"]
        .iter()
        .any(|k| fname.contains(k))
    {
        return (ModelRole::Landmarker, precision, 120);
    }
    if ["gfpgan", "codeformer", "gpen", "restore"]
        .iter()
        .any(|k| fname.contains(k))
    {
        let vram = if precision == "fp16" { 620 } else { 1050 };
        return (ModelRole::Restorer, precision, vram);
    }
    if [
        "swap",
        "hyperswap",
        "simswap",
        "inswapper",
        "blendswap",
    ]
    .iter()
    .any(|k| fname.contains(k))
    {
        let vram = if precision == "fp16" { 560 } else { 900 };
        return (ModelRole::Swapper, precision, vram);
    }
    (ModelRole::Swapper, precision, 700)
}

/// Offline model registry backed by `manifest.json`, `.fp16_variants.json`, and SHA-256 checks.
pub struct ModelRegistry {
    config: AppConfig,
    models: Mutex<HashMap<String, RegisteredModel>>,
    hash_cache: Mutex<HashMap<PathBuf, (u64, String)>>,
}

impl ModelRegistry {
    pub fn new(config: AppConfig) -> Result<Self> {
        let registry = Self {
            config,
            models: Mutex::new(HashMap::new()),
            hash_cache: Mutex::new(HashMap::new()),
        };
        registry.rescan(false)?;
        Ok(registry)
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    fn get_sha256(&self, path: &Path, force_rehash: bool) -> Result<String> {
        let len = fs::metadata(path)?.len();
        if !force_rehash {
            let cache = self.hash_cache.lock().expect("hash cache lock poisoned");
            if let Some((cached_len, digest)) = cache.get(path) {
                if *cached_len == len {
                    return Ok(digest.clone());
                }
            }
        }
        let digest = compute_sha256(path)?;
        let mut cache = self.hash_cache.lock().expect("hash cache lock poisoned");
        cache.insert(path.to_path_buf(), (len, digest.clone()));
        Ok(digest)
    }

    fn inspect_file(&self, model: &mut RegisteredModel, force_rehash: bool) {
        if !model.path.is_file() {
            model.present = false;
            model.sha256_actual = None;
            model.size_mb = 0.0;
            model.verified = false;
            model.signature_valid = None;
            model.validation_error = None;
            model.hash_mismatch = false;
            return;
        }

        model.present = true;
        let bytes = fs::metadata(&model.path).map(|m| m.len()).unwrap_or(0);
        model.size_mb = ((bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;

        match self.get_sha256(&model.path, force_rehash) {
            Ok(d) => model.sha256_actual = Some(d),
            Err(err) => {
                model.sha256_actual = None;
                model.validation_error = Some(format!("SHA-256 read error: {err}"));
            }
        }

        let sig = validate_onnx_signature(&model.path, model.role, &model.expected_io);
        model.signature_valid = Some(sig.valid);
        model.validation_error = sig.error;

        if let Some(layout) = sig.layout {
            model
                .preprocess
                .entry("layout".to_string())
                .or_insert(serde_json::Value::String(layout));
        }
        if let Some([h, w]) = sig.input_hw {
            model.preprocess.entry("input_hw".to_string()).or_insert_with(|| {
                serde_json::json!([h, w])
            });
        }
        if model.precision != "fp16" && model.precision != "mixed" {
            if let Some(det_p) = sig.detected_precision {
                if det_p == "fp16" {
                    model.precision = det_p;
                }
            }
        }

        if let Some(expected) = &model.sha256_expected {
            let mismatch = model.sha256_actual.as_deref() != Some(expected.as_str());
            model.hash_mismatch = mismatch;
            model.verified = !mismatch && sig.valid;
            if mismatch && model.validation_error.is_none() {
                model.validation_error = Some(format!(
                    "SHA-256 mismatch: expected {}, got {}",
                    expected,
                    model.sha256_actual.as_deref().unwrap_or("<none>")
                ));
            }
        } else {
            model.hash_mismatch = false;
            model.verified = false;
        }
    }

    pub fn rescan(&self, force_rehash: bool) -> Result<Vec<RegisteredModel>> {
        let checkpoints_dir = &self.config.checkpoints_dir;
        if checkpoints_dir.exists() {
            // Do not fail if checkpoints dir already exists.
        } else {
            let _ = fs::create_dir_all(checkpoints_dir);
        }

        let mut entries: HashMap<String, RegisteredModel> = HashMap::new();
        let mut known_filenames: HashSet<String> = HashSet::new();

        if self.config.manifest_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&self.config.manifest_path) {
                if let Ok(manifest) = serde_json::from_str::<ManifestFile>(&raw) {
                    for item in manifest.models {
                        known_filenames.insert(item.filename.clone());
                        for a in &item.aliases {
                            known_filenames.insert(a.clone());
                        }

                        let primary_path = checkpoints_dir.join(&item.filename);
                        let mut resolved_path = primary_path.clone();
                        let mut resolved_filename = item.filename.clone();
                        if !primary_path.is_file() {
                            for alias in &item.aliases {
                                let cand = checkpoints_dir.join(alias);
                                if cand.is_file() {
                                    resolved_path = cand;
                                    resolved_filename = alias.clone();
                                    break;
                                }
                            }
                        }

                        let sha_expected = item
                            .sha256
                            .map(|s| s.trim().to_ascii_lowercase())
                            .filter(|s| !s.is_empty());

                        let mut model = RegisteredModel {
                            id: item.id.clone(),
                            role: item.role,
                            name: item.name.unwrap_or_else(|| item.id.clone()),
                            filename: resolved_filename,
                            path: resolved_path,
                            sha256_expected: sha_expected,
                            sha256_actual: None,
                            verified: false,
                            present: false,
                            size_mb: 0.0,
                            est_vram_mb: item.est_vram_mb,
                            precision: item.precision,
                            license_notice: item.license_notice.unwrap_or_else(|| {
                                "User-supplied ONNX checkpoint; verify upstream model license."
                                    .to_string()
                            }),
                            expected_io: item.expected_io,
                            preprocess: item.preprocess,
                            aliases: item.aliases,
                            signature_valid: None,
                            validation_error: None,
                            hash_mismatch: false,
                            in_manifest: true,
                        };
                        self.inspect_file(&mut model, force_rehash);
                        entries.insert(model.id.clone(), model);
                    }
                }
            }
        }

        if self.config.fp16_variants_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&self.config.fp16_variants_path) {
                if let Ok(file) = serde_json::from_str::<Fp16VariantsFile>(&raw) {
                    for (fname, meta) in file.variants {
                        if known_filenames.contains(&fname) {
                            continue;
                        }
                        let fpath = checkpoints_dir.join(&fname);
                        if !fpath.is_file() {
                            continue;
                        }
                        known_filenames.insert(fname.clone());
                        let stem = fpath
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&fname)
                            .to_string();
                        let mut vid = meta.id.unwrap_or(stem);
                        if entries.contains_key(&vid) {
                            vid = format!("{vid}_fp16");
                        }
                        let sha_expected = meta
                            .sha256
                            .map(|s| s.trim().to_ascii_lowercase())
                            .filter(|s| !s.is_empty());
                        let mut model = RegisteredModel {
                            id: vid.clone(),
                            role: meta.role,
                            name: meta.name.unwrap_or_else(|| format!("{vid} (FP16)")),
                            filename: fname,
                            path: fpath,
                            sha256_expected: sha_expected,
                            sha256_actual: None,
                            verified: false,
                            present: false,
                            size_mb: 0.0,
                            est_vram_mb: meta.est_vram_mb,
                            precision: "fp16".to_string(),
                            license_notice: meta
                                .license_notice
                                .unwrap_or_else(|| "FP16-optimized local checkpoint.".to_string()),
                            expected_io: meta.expected_io,
                            preprocess: meta.preprocess,
                            aliases: Vec::new(),
                            signature_valid: None,
                            validation_error: None,
                            hash_mismatch: false,
                            in_manifest: false,
                        };
                        self.inspect_file(&mut model, force_rehash);
                        entries.insert(model.id.clone(), model);
                    }
                }
            }
        }

        if let Ok(read_dir) = fs::read_dir(checkpoints_dir) {
            let mut extra_paths: Vec<PathBuf> = read_dir
                .filter_map(|e| e.ok().map(|de| de.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("onnx"))
                            .unwrap_or(false)
                })
                .collect();
            extra_paths.sort();

            for onnx_path in extra_paths {
                let Some(fname) = onnx_path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if known_filenames.contains(fname) {
                    continue;
                }
                let stem = onnx_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(fname);
                let (role, precision, est_vram) = infer_custom_role(&onnx_path);
                let mut model_id = stem.to_string();
                let mut suffix = 2usize;
                while entries.contains_key(&model_id) {
                    model_id = format!("{stem}_{suffix}");
                    suffix += 1;
                }
                let mut model = RegisteredModel {
                    id: model_id,
                    role,
                    name: stem.to_string(),
                    filename: fname.to_string(),
                    path: onnx_path,
                    sha256_expected: None,
                    sha256_actual: None,
                    verified: false,
                    present: false,
                    size_mb: 0.0,
                    est_vram_mb: est_vram,
                    precision,
                    license_notice: "Custom local ONNX checkpoint (unlisted in manifest.json; verify provenance & license).".to_string(),
                    expected_io: BTreeMap::new(),
                    preprocess: BTreeMap::new(),
                    aliases: Vec::new(),
                    signature_valid: None,
                    validation_error: None,
                    hash_mismatch: false,
                    in_manifest: false,
                };
                self.inspect_file(&mut model, force_rehash);
                entries.insert(model.id.clone(), model);
            }
        }

        let list: Vec<RegisteredModel> = entries.values().cloned().collect();
        let mut guard = self.models.lock().expect("registry lock poisoned");
        *guard = entries;
        Ok(list)
    }

    pub fn list_models(&self) -> Vec<RegisteredModel> {
        let guard = self.models.lock().expect("registry lock poisoned");
        let mut items: Vec<RegisteredModel> = guard.values().cloned().collect();
        items.sort_by(|a, b| a.id.cmp(&b.id));
        items
    }

    pub fn get(&self, model_id: &str) -> Option<RegisteredModel> {
        self.models
            .lock()
            .expect("registry lock poisoned")
            .get(model_id)
            .cloned()
    }

    /// Select best present model for `role`, honoring `preferred_id` and `prefer_fp16`.
    /// Note: `gfpgan_1.4` (`fp16_safe: false`) stays FP32 because it has no FP16 variant and `fp16_safe() == false`.
    pub fn find_default_for_role(
        &self,
        role: ModelRole,
        allow_unverified: bool,
        prefer_fp16: bool,
        preferred_id: Option<&str>,
    ) -> Option<RegisteredModel> {
        let candidates: Vec<RegisteredModel> = {
            let guard = self.models.lock().expect("registry lock poisoned");
            guard
                .values()
                .filter(|m| {
                    m.role == role
                        && m.present
                        && m.signature_valid == Some(true)
                        && !m.hash_mismatch
                })
                .cloned()
                .collect()
        };
        if candidates.is_empty() {
            return None;
        }

        let allow_unv = allow_unverified || self.config.allow_unverified_models;

        if let Some(pid) = preferred_id {
            if let Some(m) = candidates.iter().find(|c| c.id == pid) {
                if m.verified || allow_unv {
                    return Some(m.clone());
                }
            }
        }

        let verified: Vec<RegisteredModel> =
            candidates.iter().filter(|m| m.verified).cloned().collect();
        let mut pool = if !verified.is_empty() {
            verified
        } else if allow_unv {
            candidates
        } else {
            return None;
        };

        pool.sort_by(|a, b| a.id.cmp(&b.id));

        if prefer_fp16 {
            if let Some(fp16) = pool
                .iter()
                .find(|m| m.precision == "fp16" && m.fp16_safe())
            {
                return Some(fp16.clone());
            }
        }
        pool.into_iter().next()
    }
}
