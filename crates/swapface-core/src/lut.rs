use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use rayon::prelude::*;

use crate::error::{Result, SwapError};
use crate::imgproc::ImageBgr;
use crate::schemas::LutItem;

/// Parsed Adobe `.cube` 3D LUT with domain bounds and RGB `[0, 1]` table (`[B][G][R][3]` row-major).
#[derive(Clone, Debug)]
pub struct CubeLut {
    pub lut_id: String,
    pub name: String,
    pub filename: String,
    pub size: usize,
    pub file_size_bytes: u64,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Contiguous `[b * size * size + g * size + r]` RGB values in `[0.0, 1.0]`.
    pub table: Vec<[f32; 3]>,
    /// L3-cache-friendly `64^3` packed `[B, G, R, 0]` `u32` lookup table (`idx = (b << 12) | (g << 6) | r`).
    packed_64: Vec<u32>,
}

impl CubeLut {
    /// Parse a standard Adobe `.cube` 3D LUT file from disk (supports `LUT_3D_SIZE` up to 64^3+).
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let meta = fs::metadata(path)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("lut")
            .to_string();
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("lut.cube")
            .to_string();
        Self::parse_str(&raw, stem, filename, meta.len())
    }

    pub fn parse_str(
        raw: &str,
        lut_id: String,
        filename: String,
        file_size_bytes: u64,
    ) -> Result<Self> {
        let mut name = lut_id.replace('_', " ");
        let mut size: usize = 0;
        let mut domain_min = [0.0f32, 0.0, 0.0];
        let mut domain_max = [1.0f32, 1.0, 1.0];
        let mut values: Vec<[f32; 3]> = Vec::new();

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let upper = trimmed.to_ascii_uppercase();
            if upper.starts_with("TITLE") {
                if let Some((_, rest)) = trimmed.split_once(char::is_whitespace) {
                    let cleaned = rest.trim().trim_matches('"').trim_matches('\'');
                    if !cleaned.is_empty() {
                        name = cleaned.to_string();
                    }
                }
            } else if upper.starts_with("LUT_3D_SIZE") {
                let mut parts = trimmed.split_whitespace();
                let _ = parts.next();
                size = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| SwapError::Lut(format!("Invalid LUT_3D_SIZE in {filename}")))?;
            } else if upper.starts_with("LUT_1D_SIZE") {
                return Err(SwapError::Lut(format!(
                    "1D .cube LUTs are not supported: {filename}"
                )));
            } else if upper.starts_with("DOMAIN_MIN") {
                let coords: Vec<f32> = trimmed
                    .split_whitespace()
                    .skip(1)
                    .take(3)
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if coords.len() == 3 {
                    domain_min = [coords[0], coords[1], coords[2]];
                }
            } else if upper.starts_with("DOMAIN_MAX") {
                let coords: Vec<f32> = trimmed
                    .split_whitespace()
                    .skip(1)
                    .take(3)
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if coords.len() == 3 {
                    domain_max = [coords[0], coords[1], coords[2]];
                }
            } else {
                let mut parts = trimmed.split_whitespace();
                if let (Some(r), Some(g), Some(b)) = (parts.next(), parts.next(), parts.next()) {
                    if let (Ok(rf), Ok(gf), Ok(bf)) =
                        (r.parse::<f32>(), g.parse::<f32>(), b.parse::<f32>())
                    {
                        values.push([
                            rf.clamp(0.0, 1.0),
                            gf.clamp(0.0, 1.0),
                            bf.clamp(0.0, 1.0),
                        ]);
                    }
                }
            }
        }

        if size <= 1 || size > 129 {
            return Err(SwapError::Lut(format!(
                "Invalid or missing LUT_3D_SIZE ({size}) in {filename}"
            )));
        }
        let expected = size * size * size;
        if values.len() != expected {
            return Err(SwapError::Lut(format!(
                "LUT {filename} has {} entries, expected {expected} for size {size}",
                values.len()
            )));
        }

        let packed_64 = build_packed_64_table(size, domain_min, domain_max, &values);
        Ok(Self {
            lut_id,
            name,
            filename,
            size,
            file_size_bytes,
            domain_min,
            domain_max,
            table: values,
            packed_64,
        })
    }

    /// Trilinearly sample the 3D LUT for normalized RGB in `[0.0, 1.0]`.
    #[inline]
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        sample_trilinear_raw(self.size, self.domain_min, self.domain_max, &self.table, rgb)
    }

    /// Apply this LUT to a BGR `u8` image in-place using the L3-cached `64^3` table + `rayon` row parallelism.
    pub fn apply_bgr_fast(&self, frame: &mut ImageBgr, intensity: f32) {
        let alpha = intensity.clamp(0.0, 1.0);
        if alpha <= 0.001 || frame.width == 0 || frame.height == 0 {
            return;
        }
        let table = &self.packed_64;
        let row_bytes = frame.width * 3;
        if alpha >= 0.999 {
            frame.data.par_chunks_mut(row_bytes).for_each(|row| {
                for px in row.chunks_exact_mut(3) {
                    let idx = ((px[0] as usize >> 2) << 12)
                        | ((px[1] as usize >> 2) << 6)
                        | (px[2] as usize >> 2);
                    let packed = table[idx];
                    px[0] = (packed & 0xff) as u8;
                    px[1] = ((packed >> 8) & 0xff) as u8;
                    px[2] = ((packed >> 16) & 0xff) as u8;
                }
            });
        } else {
            let inv_a = 1.0 - alpha;
            frame.data.par_chunks_mut(row_bytes).for_each(|row| {
                for px in row.chunks_exact_mut(3) {
                    let idx = ((px[0] as usize >> 2) << 12)
                        | ((px[1] as usize >> 2) << 6)
                        | (px[2] as usize >> 2);
                    let packed = table[idx];
                    let mb = (packed & 0xff) as f32;
                    let mg = ((packed >> 8) & 0xff) as f32;
                    let mr = ((packed >> 16) & 0xff) as f32;
                    px[0] = (px[0] as f32 * inv_a + mb * alpha + 0.5).clamp(0.0, 255.0) as u8;
                    px[1] = (px[1] as f32 * inv_a + mg * alpha + 0.5).clamp(0.0, 255.0) as u8;
                    px[2] = (px[2] as f32 * inv_a + mr * alpha + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        }
    }

    /// Exact trilinear `rayon`-parallel LUT application directly from the 3D table (no 6-bit quantization).
    pub fn apply_bgr_trilinear(&self, frame: &mut ImageBgr, intensity: f32) {
        let alpha = intensity.clamp(0.0, 1.0);
        if alpha <= 0.001 || frame.width == 0 || frame.height == 0 {
            return;
        }
        let inv_a = 1.0 - alpha;
        let row_bytes = frame.width * 3;
        frame.data.par_chunks_mut(row_bytes).for_each(|row| {
            for px in row.chunks_exact_mut(3) {
                let rgb = [
                    px[2] as f32 * (1.0 / 255.0),
                    px[1] as f32 * (1.0 / 255.0),
                    px[0] as f32 * (1.0 / 255.0),
                ];
                let mapped = self.sample_trilinear(rgb);
                let mb = mapped[2] * 255.0;
                let mg = mapped[1] * 255.0;
                let mr = mapped[0] * 255.0;
                if alpha >= 0.999 {
                    px[0] = (mb + 0.5).clamp(0.0, 255.0) as u8;
                    px[1] = (mg + 0.5).clamp(0.0, 255.0) as u8;
                    px[2] = (mr + 0.5).clamp(0.0, 255.0) as u8;
                } else {
                    px[0] = (px[0] as f32 * inv_a + mb * alpha + 0.5).clamp(0.0, 255.0) as u8;
                    px[1] = (px[1] as f32 * inv_a + mg * alpha + 0.5).clamp(0.0, 255.0) as u8;
                    px[2] = (px[2] as f32 * inv_a + mr * alpha + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
    }

    pub fn to_item(&self) -> LutItem {
        LutItem {
            id: self.lut_id.clone(),
            name: self.name.clone(),
            filename: self.filename.clone(),
            size: self.size,
            file_size_bytes: self.file_size_bytes,
        }
    }
}

#[inline]
fn sample_trilinear_raw(
    size: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    table: &[[f32; 3]],
    rgb: [f32; 3],
) -> [f32; 3] {
    let n_max = (size - 1) as f32;
    let span_r = (domain_max[0] - domain_min[0]).max(1e-6);
    let span_g = (domain_max[1] - domain_min[1]).max(1e-6);
    let span_b = (domain_max[2] - domain_min[2]).max(1e-6);

    let rs = ((rgb[0] - domain_min[0]) / span_r).clamp(0.0, 1.0) * n_max;
    let gs = ((rgb[1] - domain_min[1]) / span_g).clamp(0.0, 1.0) * n_max;
    let bs = ((rgb[2] - domain_min[2]) / span_b).clamp(0.0, 1.0) * n_max;

    let r0 = (rs.floor() as usize).min(size - 1);
    let g0 = (gs.floor() as usize).min(size - 1);
    let b0 = (bs.floor() as usize).min(size - 1);
    let r1 = (r0 + 1).min(size - 1);
    let g1 = (g0 + 1).min(size - 1);
    let b1 = (b0 + 1).min(size - 1);

    let fr = rs - r0 as f32;
    let fg = gs - g0 as f32;
    let fb = bs - b0 as f32;

    let idx = |b: usize, g: usize, r: usize| -> usize { (b * size + g) * size + r };

    let c000 = table[idx(b0, g0, r0)];
    let c001 = table[idx(b0, g0, r1)];
    let c010 = table[idx(b0, g1, r0)];
    let c011 = table[idx(b0, g1, r1)];
    let c100 = table[idx(b1, g0, r0)];
    let c101 = table[idx(b1, g0, r1)];
    let c110 = table[idx(b1, g1, r0)];
    let c111 = table[idx(b1, g1, r1)];

    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let c00 = c000[ch] * (1.0 - fr) + c001[ch] * fr;
        let c01 = c010[ch] * (1.0 - fr) + c011[ch] * fr;
        let c10 = c100[ch] * (1.0 - fr) + c101[ch] * fr;
        let c11 = c110[ch] * (1.0 - fr) + c111[ch] * fr;
        let c0 = c00 * (1.0 - fg) + c01 * fg;
        let c1 = c10 * (1.0 - fg) + c11 * fg;
        out[ch] = (c0 * (1.0 - fb) + c1 * fb).clamp(0.0, 1.0);
    }
    out
}

fn build_packed_64_table(
    size: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    table: &[[f32; 3]],
) -> Vec<u32> {
    let mut out = vec![0u32; 64 * 64 * 64];
    for b_i in 0..64 {
        let bv = (b_i as f32 * 4.0 + 1.5) * (1.0 / 255.0);
        for g_i in 0..64 {
            let gv = (g_i as f32 * 4.0 + 1.5) * (1.0 / 255.0);
            for r_i in 0..64 {
                let rv = (r_i as f32 * 4.0 + 1.5) * (1.0 / 255.0);
                let mapped = sample_trilinear_raw(size, domain_min, domain_max, table, [rv, gv, bv]);
                let rb = (mapped[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let gb = (mapped[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                let bb = (mapped[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                out[(b_i << 12) | (g_i << 6) | r_i] = bb | (gb << 8) | (rb << 16);
            }
        }
    }
    out
}

/// Thread-safe L3-friendly cache for parsed `.cube` LUTs keyed by path + mtime.
#[derive(Debug, Default)]
pub struct LutCache {
    entries: Mutex<HashMap<PathBuf, (u128, Arc<CubeLut>)>>,
}

impl LutCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, path: &Path) -> Result<Arc<CubeLut>> {
        let mtime_ns = fs::metadata(path)?
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        {
            let guard = self.entries.lock().expect("lut cache lock poisoned");
            if let Some((cached_mtime, lut)) = guard.get(path) {
                if *cached_mtime == mtime_ns {
                    return Ok(Arc::clone(lut));
                }
            }
        }

        let parsed = Arc::new(CubeLut::from_file(path)?);
        let mut guard = self.entries.lock().expect("lut cache lock poisoned");
        if guard.len() >= 16 {
            if let Some(oldest) = guard.keys().next().cloned() {
                guard.remove(&oldest);
            }
        }
        guard.insert(path.to_path_buf(), (mtime_ns, Arc::clone(&parsed)));
        Ok(parsed)
    }

    pub fn scan_luts(&self, luts_dir: &Path) -> Vec<LutItem> {
        if !luts_dir.is_dir() {
            return Vec::new();
        }
        let Ok(read_dir) = fs::read_dir(luts_dir) else {
            return Vec::new();
        };
        let mut paths: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("cube"))
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();

        let mut items = Vec::new();
        for p in paths {
            if let Ok(lut) = self.get(&p) {
                items.push(lut.to_item());
            }
        }
        items
    }
}
