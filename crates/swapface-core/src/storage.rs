use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use ndarray::Array3;

use crate::error::Result;
use crate::schemas::{AppSettingsPayload, ColorTransferMode, DetectedFaceSummary, GalleryItem, JobKind};

const LEGACY_DET_THRESH: f32 = 0.5;
const LEGACY_SMOOTHING: f32 = 0.65;
const LEGACY_DETAIL_BOOST: f32 = 0.5;

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4
}

/// Write `bytes` atomically to `target` using a temporary file in the same directory + rename.
pub fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_path = parent.join(format!(".{stem}.tmp.{pid}.{nanos}"));

    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

static HEX_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn generate_hex_id(len: usize) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seq = HEX_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let lo = splitmix64((nanos as u64) ^ pid.rotate_left(17) ^ seq);
    let hi = splitmix64(
        ((nanos >> 64) as u64)
            ^ pid.rotate_left(41)
            ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ lo,
    );
    let mixed = ((hi as u128) << 64) | (lo as u128);
    let full = format!("{mixed:032x}");
    full.chars().take(len).collect()
}

fn iso_timestamp_now() -> String {
    // Format current UTC epoch seconds/millis as RFC 3339 compatible ISO string without external chrono dep.
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Howard Hinnant civil-from-days algorithm for accurate UTC date-time.
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}+00:00")
}

/// Returns `true` if `s` matches the exact untouched legacy default tuple (`SPEC.md` §5.2.1).
pub fn is_untouched_legacy_defaults(s: &AppSettingsPayload) -> bool {
    s.color_transfer_mode == ColorTransferMode::Lab
        && !s.hold_lost_face
        && approx_eq(s.face_detection_threshold, LEGACY_DET_THRESH)
        && approx_eq(s.face_tracking_smoothing, LEGACY_SMOOTHING)
        && approx_eq(s.restorer_detail_boost, LEGACY_DETAIL_BOOST)
}

/// Thread-safe persistent local JSON settings store (`outputs/settings.json`).
pub struct SettingsStore {
    outputs_dir: PathBuf,
    path: PathBuf,
    lock: Mutex<AppSettingsPayload>,
}

impl SettingsStore {
    pub fn new(outputs_dir: impl AsRef<Path>) -> Result<Self> {
        let outputs_dir = outputs_dir.as_ref().to_path_buf();
        let path = outputs_dir.join("settings.json");
        let (payload, migrated) = Self::load_from_disk(&outputs_dir, &path);
        let store = Self {
            outputs_dir,
            path,
            lock: Mutex::new(payload),
        };
        if migrated {
            let current = store.get();
            store.persist(&current)?;
        }
        Ok(store)
    }

    fn default_for_dir(outputs_dir: &Path) -> AppSettingsPayload {
        AppSettingsPayload {
            output_dir: outputs_dir.to_string_lossy().into_owned(),
            ..AppSettingsPayload::default()
        }
    }

    fn load_from_disk(outputs_dir: &Path, path: &Path) -> (AppSettingsPayload, bool) {
        if path.is_file() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(mut parsed) = serde_json::from_str::<AppSettingsPayload>(&raw) {
                    if parsed.output_dir.trim().is_empty() {
                        parsed.output_dir = outputs_dir.to_string_lossy().into_owned();
                    }
                    if is_untouched_legacy_defaults(&parsed) {
                        let defaults = AppSettingsPayload::default();
                        parsed.color_transfer_mode = defaults.color_transfer_mode;
                        parsed.hold_lost_face = defaults.hold_lost_face;
                        parsed.face_detection_threshold = defaults.face_detection_threshold;
                        parsed.face_tracking_smoothing = defaults.face_tracking_smoothing;
                        parsed.restorer_detail_boost = defaults.restorer_detail_boost;
                        return (parsed, true);
                    }
                    return (parsed, false);
                }
            }
        }
        (Self::default_for_dir(outputs_dir), false)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self) -> AppSettingsPayload {
        self.lock.lock().expect("settings lock poisoned").clone()
    }

    pub fn update(&self, mut payload: AppSettingsPayload) -> Result<AppSettingsPayload> {
        fs::create_dir_all(&self.outputs_dir)?;
        if payload.output_dir.trim().is_empty() {
            payload.output_dir = self.outputs_dir.to_string_lossy().into_owned();
        }
        fs::create_dir_all(&payload.output_dir)?;
        self.persist(&payload)?;
        let mut guard = self.lock.lock().expect("settings lock poisoned");
        *guard = payload.clone();
        Ok(payload)
    }

    fn persist(&self, payload: &AppSettingsPayload) -> Result<()> {
        let json = serde_json::to_vec_pretty(payload)?;
        write_atomic(&self.path, &json)
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct GalleryFile {
    #[serde(default)]
    items: Vec<GalleryItem>,
}

/// Thread-safe capped output history store (`outputs/gallery.json`).
pub struct GalleryStore {
    outputs_dir: PathBuf,
    path: PathBuf,
    max_items: usize,
    items: Mutex<Vec<GalleryItem>>,
}

impl GalleryStore {
    pub fn new(outputs_dir: impl AsRef<Path>, max_items: usize) -> Self {
        let outputs_dir = outputs_dir.as_ref().to_path_buf();
        let path = outputs_dir.join("gallery.json");
        let items = Self::load_items(&path);
        Self {
            outputs_dir,
            path,
            max_items: max_items.max(1),
            items: Mutex::new(items),
        }
    }

    fn load_items(path: &Path) -> Vec<GalleryItem> {
        if path.is_file() {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(file) = serde_json::from_str::<GalleryFile>(&raw) {
                    return file.items;
                }
            }
        }
        Vec::new()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn list_items(&self) -> Vec<GalleryItem> {
        self.items.lock().expect("gallery lock poisoned").clone()
    }

    pub fn record(
        &self,
        kind: JobKind,
        output_path: impl Into<String>,
        thumbnail_b64: Option<String>,
        faces_swapped: Option<u64>,
        elapsed_ms: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        source_label: Option<String>,
    ) -> Result<GalleryItem> {
        let item = GalleryItem {
            id: generate_hex_id(12),
            kind,
            output_path: output_path.into(),
            created_at: iso_timestamp_now(),
            thumbnail_b64,
            faces_swapped,
            elapsed_ms,
            width,
            height,
            source_label,
        };
        let mut guard = self.items.lock().expect("gallery lock poisoned");
        guard.insert(0, item.clone());
        if guard.len() > self.max_items {
            guard.truncate(self.max_items);
        }
        self.save_locked(&guard)?;
        Ok(item)
    }

    pub fn add_item(&self, item: GalleryItem) -> Result<()> {
        let mut guard = self.items.lock().expect("gallery lock poisoned");
        guard.insert(0, item);
        if guard.len() > self.max_items {
            guard.truncate(self.max_items);
        }
        self.save_locked(&guard)
    }

    pub fn delete(&self, item_id: &str) -> Result<bool> {
        let mut guard = self.items.lock().expect("gallery lock poisoned");
        let before = guard.len();
        guard.retain(|it| it.id != item_id);
        let deleted = guard.len() < before;
        if deleted {
            self.save_locked(&guard)?;
        }
        Ok(deleted)
    }

    fn save_locked(&self, items: &[GalleryItem]) -> Result<()> {
        fs::create_dir_all(&self.outputs_dir)?;
        let payload = GalleryFile {
            items: items.to_vec(),
        };
        let json = serde_json::to_vec_pretty(&payload)?;
        write_atomic(&self.path, &json)
    }
}

/// Extracted features and aligned crops for a single source portrait face.
#[derive(Clone, Debug)]
pub struct SourceFaceRecord {
    pub summary: DetectedFaceSummary,
    pub embedding: Vec<f32>,
    pub kps5: [[f32; 2]; 5],
    pub kps68: Option<Vec<[f32; 2]>>,
    pub kps68_ffhq_512: Option<Vec<[f32; 2]>>,
    /// Aligned FFHQ 512x512 BGR crop (`512 * 512 * 3`).
    pub ffhq_512_bgr: Option<Array3<u8>>,
    /// Soft hair mask in FFHQ 512x512 space.
    pub hair_mask_512: Option<Vec<f32>>,
    /// Soft full-head mask in FFHQ 512x512 space.
    pub head_mask_512: Option<Vec<f32>>,
    /// Cached LivePortrait 3D feature volume (`[1, C, D, H, W]`) in RAM.
    pub lp_feature_volume: Option<(Vec<usize>, Vec<f32>)>,
    /// Cached LivePortrait canonical source keypoints/pose data.
    pub lp_source_motion: Option<Vec<f32>>,
}

/// Analyzed source portrait entry containing one or more detected faces.
#[derive(Clone, Debug)]
pub struct SourcePortraitRecord {
    pub source_id: String,
    pub label: Option<String>,
    pub width: u32,
    pub height: u32,
    pub faces: Vec<SourceFaceRecord>,
}

/// Thread-safe in-memory vault storing analyzed source portraits (embeddings, crops, features).
#[derive(Debug, Default)]
pub struct SourceVault {
    entries: Mutex<HashMap<String, Arc<SourcePortraitRecord>>>,
    order: Mutex<Vec<String>>,
    max_entries: usize,
}

impl SourceVault {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            order: Mutex::new(Vec::new()),
            max_entries: max_entries.max(1),
        }
    }

    pub fn insert(&self, record: SourcePortraitRecord) -> Arc<SourcePortraitRecord> {
        let id = record.source_id.clone();
        let arc = Arc::new(record);
        let mut map = self.entries.lock().expect("vault entries lock poisoned");
        let mut ord = self.order.lock().expect("vault order lock poisoned");
        if !map.contains_key(&id) {
            ord.push(id.clone());
        }
        map.insert(id, Arc::clone(&arc));
        while ord.len() > self.max_entries {
            if let Some(evict_id) = ord.first().cloned() {
                ord.remove(0);
                map.remove(&evict_id);
            }
        }
        arc
    }

    pub fn get(&self, source_id: &str) -> Option<Arc<SourcePortraitRecord>> {
        self.entries
            .lock()
            .expect("vault entries lock poisoned")
            .get(source_id)
            .cloned()
    }

    pub fn list_ids(&self) -> Vec<String> {
        self.order
            .lock()
            .expect("vault order lock poisoned")
            .clone()
    }

    pub fn remove(&self, source_id: &str) -> bool {
        let mut map = self.entries.lock().expect("vault entries lock poisoned");
        let mut ord = self.order.lock().expect("vault order lock poisoned");
        ord.retain(|k| k != source_id);
        map.remove(source_id).is_some()
    }

    pub fn clear(&self) {
        let mut map = self.entries.lock().expect("vault entries lock poisoned");
        let mut ord = self.order.lock().expect("vault order lock poisoned");
        map.clear();
        ord.clear();
    }

    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("vault entries lock poisoned")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
