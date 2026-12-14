use std::collections::HashMap;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32, DetectedFace};
use crate::error::Result;
use crate::imgproc::{align_face, estimate_face_pose_5pt, AlignTemplate, ImageBgr};
use crate::schemas::{FaceMappingSlot, TargetFaceMode};
use crate::vram::LoadedSession;

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm = vec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if norm <= 1e-8 {
        return vec.to_vec();
    }
    let inv = (1.0 / norm) as f32;
    vec.iter().map(|&v| v * inv).collect()
}

pub fn compute_face_quality(aligned_112_bgr: &ImageBgr, face: &DetectedFace) -> f32 {
    let w = aligned_112_bgr.width;
    let h = aligned_112_bgr.height;
    let mut gray = vec![0.0f32; w * h];
    for (i, px) in aligned_112_bgr.data.chunks_exact(3).enumerate() {
        gray[i] = 0.114 * px[0] as f32 + 0.587 * px[1] as f32 + 0.299 * px[2] as f32;
    }

    // Inner 80x80 core Laplacian variance & exposure stats
    let y0 = 16usize.min(h.saturating_sub(2));
    let y1 = 96usize.min(h.saturating_sub(1));
    let x0 = 16usize.min(w.saturating_sub(2));
    let x1 = 96usize.min(w.saturating_sub(1));
    let mut lap_vals = Vec::new();
    let mut core_vals = Vec::new();
    for y in y0.max(1)..y1 {
        for x in x0.max(1)..x1 {
            let c = gray[y * w + x];
            core_vals.push(c);
            let lap = gray[(y - 1) * w + x]
                + gray[(y + 1) * w + x]
                + gray[y * w + (x - 1)]
                + gray[y * w + (x + 1)]
                - 4.0 * c;
            lap_vals.push(lap);
        }
    }

    let n = core_vals.len().max(1) as f32;
    let mean_lap = lap_vals.iter().sum::<f32>() / n;
    let lap_var = lap_vals
        .iter()
        .map(|&v| (v - mean_lap).powi(2))
        .sum::<f32>()
        / n;
    let sharp_q = lap_var / (lap_var + 75.0);

    let mean_y = core_vals.iter().sum::<f32>() / n;
    let std_y = (core_vals
        .iter()
        .map(|&v| (v - mean_y).powi(2))
        .sum::<f32>()
        / n)
        .sqrt();
    let mut exp_q = 1.0f32;
    if mean_y < 35.0 {
        exp_q *= (mean_y / 35.0).max(0.35);
    } else if mean_y > 225.0 {
        exp_q *= ((255.0 - mean_y) / 30.0).max(0.35);
    }
    if std_y < 14.0 {
        exp_q *= (std_y / 14.0).max(0.45);
    }

    let bw = (face.bbox[2] - face.bbox[0]).max(1.0);
    let bh = (face.bbox[3] - face.bbox[1]).max(1.0);
    let size_q = (bw.min(bh) / 112.0).clamp(0.25, 1.0);

    let (_, yaw_proxy, pitch_proxy) = estimate_face_pose_5pt(&face.kps5);
    let pose_q = (1.0 - 0.35 * yaw_proxy - 0.20 * pitch_proxy.abs()).clamp(0.35, 1.0);
    let det_q = face.score.clamp(0.20, 1.0);
    let kps_q = face
        .kps_scores
        .map(|ks| (ks.iter().sum::<f32>() / 5.0).clamp(0.30, 1.0))
        .unwrap_or(1.0);

    ((0.30 * sharp_q + 0.25 * size_q + 0.20 * pose_q + 0.15 * det_q + 0.10 * kps_q) * exp_q)
        .clamp(0.05, 1.0)
}

pub fn aggregate_embeddings(embeddings: &[Vec<f32>], qualities: Option<&[f32]>) -> Vec<f32> {
    if embeddings.is_empty() {
        return vec![0.0; 512];
    }
    if embeddings.len() == 1 {
        return l2_normalize(&embeddings[0]);
    }
    let dim = embeddings[0].len();
    let normed: Vec<Vec<f32>> = embeddings.iter().map(|e| l2_normalize(e)).collect();
    let q: Vec<f32> = match qualities {
        Some(qs) if qs.len() == embeddings.len() => qs.iter().map(|&v| v.clamp(0.05, 1.0)).collect(),
        _ => vec![1.0; embeddings.len()],
    };

    let mut sum0 = vec![0.0f32; dim];
    for (emb, &qi) in normed.iter().zip(q.iter()) {
        for (s, &e) in sum0.iter_mut().zip(emb.iter()) {
            *s += e * qi;
        }
    }
    let proto0 = l2_normalize(&sum0);
    let mut sum1 = vec![0.0f32; dim];
    for (emb, &qi) in normed.iter().zip(q.iter()) {
        let sim = cosine_similarity(emb, &proto0).clamp(0.10, 1.0);
        let w = qi * sim * sim;
        for (s, &e) in sum1.iter_mut().zip(emb.iter()) {
            *s += e * w;
        }
    }
    l2_normalize(&sum1)
}

fn flip_horizontal_bgr(img: &ImageBgr) -> ImageBgr {
    let w = img.width;
    let h = img.height;
    let mut out = vec![0u8; img.data.len()];
    for y in 0..h {
        let s_row = &img.data[y * w * 3..(y + 1) * w * 3];
        let d_row = &mut out[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let sx = (w - 1 - x) * 3;
            let dx = x * 3;
            d_row[dx] = s_row[sx];
            d_row[dx + 1] = s_row[sx + 1];
            d_row[dx + 2] = s_row[sx + 2];
        }
    }
    ImageBgr {
        width: w,
        height: h,
        data: out,
    }
}

fn needs_illumination_assist(aligned: &ImageBgr) -> (bool, f32) {
    let w = aligned.width;
    let h = aligned.height;
    let mid = w / 2;
    let mut sum_y = 0.0f32;
    let mut left_sum = 0.0f32;
    let mut right_sum = 0.0f32;
    let mut y_vals = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let px = aligned.pixel(x, y);
            let luma = 0.114 * px[0] as f32 + 0.587 * px[1] as f32 + 0.299 * px[2] as f32;
            y_vals.push(luma);
            sum_y += luma;
            if x < mid {
                left_sum += luma;
            } else {
                right_sum += luma;
            }
        }
    }
    let n = (w * h).max(1) as f32;
    let mean_y = sum_y / n;
    let std_y = (y_vals.iter().map(|&v| (v - mean_y).powi(2)).sum::<f32>() / n).sqrt();
    let left_m = left_sum / (h * mid.max(1)) as f32;
    let right_m = right_sum / (h * (w - mid).max(1)) as f32;
    let shadow_asym = (left_m - right_m).abs() / mean_y.max(15.0);
    let need = mean_y < 65.0 || mean_y > 205.0 || std_y < 22.0 || shadow_asym > 0.24;
    (need, shadow_asym)
}

fn apply_gentle_contrast_norm(aligned: &ImageBgr) -> ImageBgr {
    let mut out = aligned.clone();
    let mut luma = Vec::with_capacity(aligned.width * aligned.height);
    for px in aligned.data.chunks_exact(3) {
        luma.push(0.114 * px[0] as f32 + 0.587 * px[1] as f32 + 0.299 * px[2] as f32);
    }
    let mut sorted = luma.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p2 = sorted[(sorted.len() as f32 * 0.02) as usize];
    let p98 = sorted[((sorted.len() as f32 * 0.98) as usize).min(sorted.len().saturating_sub(1))];
    let span = (p98 - p2).max(16.0);
    for (i, px) in out.data.chunks_exact_mut(3).enumerate() {
        let y_old = luma[i].max(1.0);
        let y_eq = ((luma[i] - p2) / span * 235.0 + 10.0).clamp(0.0, 255.0);
        let y_new = 0.45 * y_old + 0.55 * y_eq;
        let ratio = (y_new / y_old).clamp(0.4, 2.2);
        for c in 0..3 {
            px[c] = (px[c] as f32 * ratio + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn refine_kps5_with_68(face: &DetectedFace) -> [[f32; 2]; 5] {
    let Some(k68) = face.kps68.as_ref().filter(|k| k.len() >= 68) else {
        return face.kps5;
    };
    let mean_pts = |sl: &[[f32; 2]]| -> [f32; 2] {
        let n = sl.len() as f32;
        [
            sl.iter().map(|p| p[0]).sum::<f32>() / n,
            sl.iter().map(|p| p[1]).sum::<f32>() / n,
        ]
    };
    let refined = [
        mean_pts(&k68[36..42]),
        mean_pts(&k68[42..48]),
        k68[30],
        k68[48],
        k68[54],
    ];
    let iod = (face.kps5[1][0] - face.kps5[0][0])
        .hypot(face.kps5[1][1] - face.kps5[0][1])
        .max(8.0);
    let max_drift = (0..5)
        .map(|i| (refined[i][0] - face.kps5[i][0]).hypot(refined[i][1] - face.kps5[i][1]))
        .fold(0.0f32, f32::max);
    if max_drift > iod * 0.25 {
        return face.kps5;
    }
    let mut blended = [[0.0f32; 2]; 5];
    for i in 0..5 {
        blended[i] = [
            0.55 * face.kps5[i][0] + 0.45 * refined[i][0],
            0.55 * face.kps5[i][1] + 0.45 * refined[i][1],
        ];
    }
    blended
}

/// ONNX ArcFace 512-d embedding extractor with flip-TTA & illumination assist.
#[derive(Debug, Default)]
pub struct FaceRecognizer;

impl FaceRecognizer {
    pub fn new() -> Self {
        Self
    }

    fn infer_raw_embedding(&self, loaded: &LoadedSession, aligned_112: &ImageBgr) -> Result<Vec<f32>> {
        let input_range = loaded
            .model
            .preprocess
            .get("input_range")
            .and_then(|v| v.as_str())
            .unwrap_or("-1_1");
        let swap_rb = loaded
            .model
            .preprocess
            .get("color_space")
            .and_then(|v| v.as_str())
            .map(|s| !s.eq_ignore_ascii_case("bgr"))
            .unwrap_or(true);

        let (scale, bias) = if input_range == "0_1" {
            (1.0f32 / 255.0, 0.0f32)
        } else {
            (1.0f32 / 127.5, -1.0f32)
        };

        let size = 112usize;
        let plane = size * size;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        for (i, px) in aligned_112.data.chunks_exact(3).enumerate() {
            let (p0, p1, p2) = if swap_rb {
                (px[2] as f32, px[1] as f32, px[0] as f32)
            } else {
                (px[0] as f32, px[1] as f32, px[2] as f32)
            };
            c0[i] = p0 * scale + bias;
            c1[i] = p1 * scale + bias;
            c2[i] = p2 * scale + bias;
        }

        let inp_meta = loaded.primary_input().unwrap();
        let inp_val = make_input_value_f32_or_f16(&[1, 3, size, size], nchw, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };
        Ok(l2_normalize(&outputs[0].1))
    }

    pub fn extract_embedding_with_quality(
        &self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        face: &DetectedFace,
        use_flip_tta: bool,
        illumination_norm: bool,
    ) -> Result<(Vec<f32>, f32)> {
        let kps_ref = refine_kps5_with_68(face);
        let (aligned, _) = align_face(image, &kps_ref, 112, AlignTemplate::Arcface, face.kps_scores);
        let quality = compute_face_quality(&aligned, face);
        let emb_orig = self.infer_raw_embedding(loaded, &aligned)?;

        let (need_illum, shadow_asym) = needs_illumination_assist(&aligned);
        let (_, yaw_proxy, _) = estimate_face_pose_5pt(&kps_ref);

        let mut emb = if use_flip_tta {
            let flipped = flip_horizontal_bgr(&aligned);
            let emb_flip = self.infer_raw_embedding(loaded, &flipped)?;
            let asym = (yaw_proxy / 0.30).min(1.0).max((shadow_asym / 0.30).min(1.0));
            let flip_w = 0.38 + 0.12 * asym;
            let blended: Vec<f32> = emb_orig
                .iter()
                .zip(emb_flip.iter())
                .map(|(&a, &b)| (1.0 - flip_w) * a + flip_w * b)
                .collect();
            l2_normalize(&blended)
        } else {
            emb_orig
        };

        if illumination_norm && need_illum {
            let clahe = apply_gentle_contrast_norm(&aligned);
            let mut emb_c = self.infer_raw_embedding(loaded, &clahe)?;
            if use_flip_tta {
                let emb_cf = self.infer_raw_embedding(loaded, &flip_horizontal_bgr(&clahe))?;
                let c_blend: Vec<f32> = emb_c
                    .iter()
                    .zip(emb_cf.iter())
                    .map(|(&a, &b)| 0.55 * a + 0.45 * b)
                    .collect();
                emb_c = l2_normalize(&c_blend);
            }
            let merged: Vec<f32> = emb
                .iter()
                .zip(emb_c.iter())
                .map(|(&a, &b)| 0.72 * a + 0.28 * b)
                .collect();
            emb = l2_normalize(&merged);
        }

        Ok((emb, quality))
    }

    pub fn extract_embedding(
        &self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        face: &DetectedFace,
    ) -> Result<Vec<f32>> {
        let (emb, _) = self.extract_embedding_with_quality(loaded, image, face, true, true)?;
        Ok(emb)
    }
}

/// Quality-weighted temporal identity prototype matcher keyed by persistent `track_id`.
#[derive(Debug, Default)]
pub struct FaceIdentityMatcher {
    prototypes: HashMap<u64, (Vec<f32>, f32)>,
}

impl FaceIdentityMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prototypes.clear();
    }

    pub fn update_prototype(&mut self, track_id: u64, emb: &[f32], quality: f32) -> Vec<f32> {
        let e_norm = l2_normalize(emb);
        let q = quality.clamp(0.05, 1.0);
        let Some((prev_emb, prev_q)) = self.prototypes.get_mut(&track_id) else {
            self.prototypes.insert(track_id, (e_norm.clone(), q));
            return e_norm;
        };
        if cosine_similarity(&e_norm, prev_emb) < 0.20 {
            return prev_emb.clone();
        }
        let weight = (0.18 * (q / (*prev_q + q * 0.5).max(0.15))).clamp(0.03, 0.45);
        let blended: Vec<f32> = prev_emb
            .iter()
            .zip(e_norm.iter())
            .map(|(&p, &c)| (1.0 - weight) * p + weight * c)
            .collect();
        let updated = l2_normalize(&blended);
        *prev_emb = updated.clone();
        *prev_q = 0.85 * *prev_q + 0.15 * q;
        updated
    }
}

pub fn select_target_faces(
    faces: &[DetectedFace],
    mode: TargetFaceMode,
    target_index: usize,
) -> Vec<usize> {
    if faces.is_empty() {
        return Vec::new();
    }
    match mode {
        TargetFaceMode::All => (0..faces.len()).collect(),
        TargetFaceMode::Index => {
            if target_index < faces.len() {
                vec![target_index]
            } else {
                Vec::new()
            }
        }
        TargetFaceMode::Largest => {
            let best_idx = faces
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    a.1.area()
                        .partial_cmp(&b.1.area())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            vec![best_idx]
        }
    }
}

/// Match a `FaceMappingSlot` against detected target faces using ArcFace cosine similarity
/// (`>= max(0.30, similarity_threshold * 0.75)`) or fallback slot index.
pub fn match_mapping_slot_to_face(
    slot: &FaceMappingSlot,
    num_faces: usize,
    target_embeddings: Option<&[Vec<f32>]>,
    used_face_indices: &[bool],
    similarity_threshold: f32,
) -> Option<usize> {
    if let (Some(ref_emb), Some(tgt_embs)) = (slot.target_embedding.as_ref(), target_embeddings) {
        let mut best_sim = (similarity_threshold * 0.75).max(0.30);
        let mut best_idx = None;
        for (idx, t_emb) in tgt_embs.iter().enumerate() {
            if idx >= used_face_indices.len() || used_face_indices[idx] {
                continue;
            }
            let sim = cosine_similarity(t_emb, ref_emb);
            if sim >= best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }
        return best_idx;
    }
    if slot.target_face_index < num_faces
        && !used_face_indices.get(slot.target_face_index).copied().unwrap_or(true)
    {
        return Some(slot.target_face_index);
    }
    None
}
