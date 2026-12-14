use std::f32::consts::PI;

use crate::detector::{bbox_iou, DetectedFace};
use crate::imgproc::{estimate_face_pose_5pt, resize_bgr, ImageBgr, Interpolation};

/// Fast scene-cut detector using 64x36 grayscale MAD + 6^3 (216-bin) RGB histogram L1 distance.
#[derive(Debug, Default)]
pub struct SceneCutDetector {
    prev_luma: Vec<f32>,
    prev_hist: Vec<f32>,
}

impl SceneCutDetector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prev_luma.clear();
        self.prev_hist.clear();
    }

    /// Analyze `frame` and return `true` if a scene cut occurred relative to the previous frame.
    pub fn check_and_update(&mut self, frame: &ImageBgr) -> bool {
        if frame.width == 0 || frame.height == 0 {
            return false;
        }
        let small = resize_bgr(frame, 64, 36, Interpolation::Linear);
        let n_px = 64 * 36;
        let mut luma = Vec::with_capacity(n_px);
        let mut hist = vec![0.0f32; 216];
        let inv_n = 1.0 / n_px as f32;

        for px in small.data.chunks_exact(3) {
            let b = px[0] as f32;
            let g = px[1] as f32;
            let r = px[2] as f32;
            luma.push(0.114 * b + 0.587 * g + 0.299 * r);
            let bi = ((px[0] as usize * 6) / 256).min(5);
            let gi = ((px[1] as usize * 6) / 256).min(5);
            let ri = ((px[2] as usize * 6) / 256).min(5);
            hist[(ri * 36) + (gi * 6) + bi] += inv_n;
        }

        let is_cut = if self.prev_luma.len() == n_px && self.prev_hist.len() == 216 {
            let mad: f32 = luma
                .iter()
                .zip(self.prev_luma.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                * inv_n;
            let hist_l1: f32 = hist
                .iter()
                .zip(self.prev_hist.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            mad > 28.0 || hist_l1 > 0.48 || (mad > 18.0 && hist_l1 > 0.32)
        } else {
            false
        };

        self.prev_luma = luma;
        self.prev_hist = hist;
        is_cut
    }
}

#[inline]
fn smoothing_factor(dt: f32, cutoff: f32) -> f32 {
    let r = 2.0 * PI * cutoff * dt.max(1e-4);
    r / (r + 1.0)
}

/// Vectorized One-Euro Filter for jitter-free bboxes and facial keypoints.
#[derive(Clone, Debug)]
pub struct OneEuroFilterVec {
    pub min_cutoff: f32,
    pub beta: f32,
    pub d_cutoff: f32,
    x_prev: Vec<f32>,
    dx_prev: Vec<f32>,
    t_prev: Option<f64>,
}

impl OneEuroFilterVec {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: Vec::new(),
            dx_prev: Vec::new(),
            t_prev: None,
        }
    }

    pub fn configure(&mut self, min_cutoff: f32, beta: f32) {
        self.min_cutoff = min_cutoff;
        self.beta = beta;
    }

    pub fn reset(&mut self) {
        self.x_prev.clear();
        self.dx_prev.clear();
        self.t_prev = None;
    }

    pub fn filter(&mut self, x: &[f32], timestamp_s: f64) -> Vec<f32> {
        let Some(t_prev) = self.t_prev else {
            self.x_prev = x.to_vec();
            self.dx_prev = vec![0.0; x.len()];
            self.t_prev = Some(timestamp_s);
            return x.to_vec();
        };
        if self.x_prev.len() != x.len() {
            self.x_prev = x.to_vec();
            self.dx_prev = vec![0.0; x.len()];
            self.t_prev = Some(timestamp_s);
            return x.to_vec();
        }
        let dt = (timestamp_s - t_prev).max(1e-3) as f32;
        self.t_prev = Some(timestamp_s);
        let a_d = smoothing_factor(dt, self.d_cutoff);

        let mut x_hat = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            let dx = (x[i] - self.x_prev[i]) / dt;
            let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev[i];
            let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
            let alpha = smoothing_factor(dt, cutoff);
            let val = alpha * x[i] + (1.0 - alpha) * self.x_prev[i];
            self.x_prev[i] = val;
            self.dx_prev[i] = dx_hat;
            x_hat.push(val);
        }
        x_hat
    }
}

#[derive(Clone, Debug)]
struct TrackSlot {
    track_id: u64,
    bbox_filter: OneEuroFilterVec,
    kps5_filter: OneEuroFilterVec,
    last_face: DetectedFace,
    miss_streak: u32,
    age: u32,
}

/// Scale-normalized IoU + center_dist + area_ratio One-Euro tracker assigning persistent `track_id: u64`
/// with 5-pt single-frame spike rejection and `hold_lost_face` support.
#[derive(Debug)]
pub struct FaceTracker {
    pub iou_thresh: f32,
    pub max_hold_frames: u32,
    smoothing: f32,
    slots: Vec<TrackSlot>,
    prev_faces: Vec<DetectedFace>,
    next_track_id: u64,
    frame_seq: u64,
}

impl Default for FaceTracker {
    fn default() -> Self {
        Self::new(0.72, 0.35, 2)
    }
}

impl FaceTracker {
    pub fn new(smoothing: f32, iou_thresh: f32, max_hold_frames: u32) -> Self {
        Self {
            iou_thresh,
            max_hold_frames,
            smoothing: smoothing.clamp(0.0, 0.98),
            slots: Vec::new(),
            prev_faces: Vec::new(),
            next_track_id: 1,
            frame_seq: 0,
        }
    }

    pub fn reset(&mut self) {
        self.slots.clear();
        self.prev_faces.clear();
        self.frame_seq = 0;
    }

    pub fn roi_hints(&self) -> Vec<[f32; 4]> {
        self.prev_faces.iter().map(|f| f.bbox).collect()
    }

    pub fn last_faces(&self) -> &[DetectedFace] {
        &self.prev_faces
    }

    fn params_from_smoothing(smoothing: f32, face_diag: f32) -> (f32, f32) {
        let s = smoothing.clamp(0.0, 0.98);
        let min_cutoff = (6.0 * (1.0 - s)).max(0.35);
        let raw_beta = (0.09 * (1.0 - s)).max(0.004);
        let scale_norm = (face_diag / 220.0).clamp(0.5, 4.5);
        (min_cutoff, raw_beta / scale_norm)
    }

    fn reject_kps5_spike(det: &DetectedFace, prev: &DetectedFace) -> [[f32; 2]; 5] {
        let mut curr = det.kps5;
        let prev_k = prev.kps5;
        if curr.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
            || prev_k.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return prev_k;
        }
        let prev_iod = (prev_k[1][0] - prev_k[0][0])
            .hypot(prev_k[1][1] - prev_k[0][1])
            .max(8.0);
        let curr_iod = (curr[1][0] - curr[0][0]).hypot(curr[1][1] - curr[0][1]);
        if curr_iod < prev_iod * 0.45 || curr_iod > prev_iod * 1.85 {
            if det.score < 0.72 {
                return prev_k;
            }
            for i in 0..5 {
                curr[i][0] = 0.75 * prev_k[i][0] + 0.25 * curr[i][0];
                curr[i][1] = 0.75 * prev_k[i][1] + 0.25 * curr[i][1];
            }
            return curr;
        }

        let mut dx: [f32; 5] = [0.0; 5];
        let mut dy: [f32; 5] = [0.0; 5];
        for i in 0..5 {
            dx[i] = curr[i][0] - prev_k[i][0];
            dy[i] = curr[i][1] - prev_k[i][1];
        }
        let mut sx = dx;
        let mut sy = dy;
        sx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_x = sx[2];
        let med_y = sy[2];

        let spike_lim = prev_iod * if det.score >= 0.75 { 0.28 } else { 0.18 };
        for i in 0..5 {
            let res = (dx[i] - med_x).hypot(dy[i] - med_y);
            if res > spike_lim {
                let pred_x = prev_k[i][0] + med_x;
                let pred_y = prev_k[i][1] + med_y;
                let keep_w = if det.score >= 0.75 { 0.25 } else { 0.15 };
                curr[i][0] = keep_w * curr[i][0] + (1.0 - keep_w) * pred_x;
                curr[i][1] = keep_w * curr[i][1] + (1.0 - keep_w) * pred_y;
            }
        }
        curr
    }

    fn match_detections(&self, detections: &[DetectedFace]) -> (Vec<Option<usize>>, Vec<bool>) {
        let mut det_to_slot = vec![None; detections.len()];
        let mut used_slots = vec![false; self.slots.len()];
        if self.slots.is_empty() || detections.is_empty() {
            return (det_to_slot, used_slots);
        }

        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (d_idx, det) in detections.iter().enumerate() {
            let db = det.bbox;
            let dcx = (db[0] + db[2]) * 0.5;
            let dcy = (db[1] + db[3]) * 0.5;
            let d_area = det.area().max(1.0);
            let d_diag = det.diag().max(8.0);

            for (s_idx, slot) in self.slots.iter().enumerate() {
                let pb = slot.last_face.bbox;
                let iou = bbox_iou(&db, &pb);
                let pcx = (pb[0] + pb[2]) * 0.5;
                let pcy = (pb[1] + pb[3]) * 0.5;
                let p_area = slot.last_face.area().max(1.0);
                let p_diag = slot.last_face.diag().max(8.0);

                let mean_diag = 0.5 * (d_diag + p_diag);
                let dist_norm = (dcx - pcx).hypot(dcy - pcy) / mean_diag.max(1.0);
                let area_ratio = d_area.min(p_area) / d_area.max(p_area);

                let valid = iou >= self.iou_thresh
                    || (iou >= (self.iou_thresh * 0.45).max(0.12)
                        && dist_norm <= 0.42
                        && area_ratio >= 0.45)
                    || (dist_norm <= 0.28 && area_ratio >= 0.50);
                if valid {
                    let score = iou + 0.35 * (1.0 - dist_norm).max(0.0) + 0.15 * area_ratio;
                    pairs.push((score, d_idx, s_idx));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        for (_, d_idx, s_idx) in pairs {
            if det_to_slot[d_idx].is_some() || used_slots[s_idx] {
                continue;
            }
            det_to_slot[d_idx] = Some(s_idx);
            used_slots[s_idx] = true;
        }
        (det_to_slot, used_slots)
    }

    /// Update tracker with current frame detections, assigning persistent `track_id`s and smoothing boxes/5-pt kps.
    pub fn update(
        &mut self,
        detections: &[DetectedFace],
        smoothing: f32,
        hold_lost_face: bool,
        timestamp_s: Option<f64>,
    ) -> Vec<DetectedFace> {
        self.smoothing = smoothing.clamp(0.0, 0.98);
        self.frame_seq += 1;
        let now = timestamp_s.unwrap_or(self.frame_seq as f64 * (1.0 / 30.0));

        if detections.is_empty() {
            if hold_lost_face && !self.slots.is_empty() {
                let mut kept = Vec::new();
                let mut held = Vec::new();
                for mut slot in std::mem::take(&mut self.slots) {
                    if slot.miss_streak < self.max_hold_frames {
                        slot.miss_streak += 1;
                        let mut f = slot.last_face.clone();
                        f.track_id = Some(slot.track_id);
                        held.push(f);
                        kept.push(slot);
                    }
                }
                if !kept.is_empty() {
                    self.slots = kept;
                    self.prev_faces = held.clone();
                    return held;
                }
            }
            self.reset();
            return Vec::new();
        }

        let (det_to_slot, used_slots) = self.match_detections(detections);
        let mut next_slots = Vec::with_capacity(detections.len() + 2);
        let mut out_faces = Vec::with_capacity(detections.len() + 2);

        for (d_idx, det) in detections.iter().enumerate() {
            let (min_cut, beta) = Self::params_from_smoothing(self.smoothing, det.diag());
            let (tid, age, fb, fk, bbox, kps5) = if let Some(s_idx) = det_to_slot[d_idx] {
                let slot = &self.slots[s_idx];
                let mut fb = slot.bbox_filter.clone();
                let mut fk = slot.kps5_filter.clone();
                if self.smoothing <= 0.01 {
                    (
                        slot.track_id,
                        slot.age + 1,
                        fb,
                        fk,
                        det.bbox,
                        det.kps5,
                    )
                } else {
                    fb.configure(min_cut, beta);
                    fk.configure(min_cut, beta);
                    let kps_clean = Self::reject_kps5_spike(det, &slot.last_face);
                    let b_out = fb.filter(&det.bbox, now);
                    let k_flat: [f32; 10] = [
                        kps_clean[0][0], kps_clean[0][1],
                        kps_clean[1][0], kps_clean[1][1],
                        kps_clean[2][0], kps_clean[2][1],
                        kps_clean[3][0], kps_clean[3][1],
                        kps_clean[4][0], kps_clean[4][1],
                    ];
                    let k_out = fk.filter(&k_flat, now);
                    let mut kps5 = [[0.0f32; 2]; 5];
                    for k in 0..5 {
                        kps5[k] = [k_out[k * 2], k_out[k * 2 + 1]];
                    }
                    (
                        slot.track_id,
                        slot.age + 1,
                        fb,
                        fk,
                        [b_out[0], b_out[1], b_out[2], b_out[3]],
                        kps5,
                    )
                }
            } else {
                let tid = self.next_track_id;
                self.next_track_id += 1;
                let mut fb = OneEuroFilterVec::new(min_cut, beta, 1.0);
                let mut fk = OneEuroFilterVec::new(min_cut, beta, 1.0);
                let _ = fb.filter(&det.bbox, now);
                let k_flat: [f32; 10] = [
                    det.kps5[0][0], det.kps5[0][1],
                    det.kps5[1][0], det.kps5[1][1],
                    det.kps5[2][0], det.kps5[2][1],
                    det.kps5[3][0], det.kps5[3][1],
                    det.kps5[4][0], det.kps5[4][1],
                ];
                let _ = fk.filter(&k_flat, now);
                (tid, 1, fb, fk, det.bbox, det.kps5)
            };

            let (roll_deg, _, _) = estimate_face_pose_5pt(&kps5);
            let face = DetectedFace {
                bbox,
                score: det.score,
                kps5,
                kps68: det.kps68.clone(),
                kps_scores: det.kps_scores,
                pose_roll_deg: roll_deg,
                detector_id: det.detector_id.clone(),
                track_id: Some(tid),
            };
            next_slots.push(TrackSlot {
                track_id: tid,
                bbox_filter: fb,
                kps5_filter: fk,
                last_face: face.clone(),
                miss_streak: 0,
                age,
            });
            out_faces.push(face);
        }

        if hold_lost_face {
            for (s_idx, slot) in self.slots.iter().enumerate() {
                if used_slots[s_idx] {
                    continue;
                }
                if slot.age >= 2 && slot.miss_streak < self.max_hold_frames {
                    let mut held_slot = slot.clone();
                    held_slot.miss_streak += 1;
                    let mut held_face = held_slot.last_face.clone();
                    held_face.track_id = Some(held_slot.track_id);
                    next_slots.push(held_slot);
                    out_faces.push(held_face);
                }
            }
        }

        out_faces.sort_by(|a, b| {
            b.area()
                .partial_cmp(&a.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.slots = next_slots;
        self.prev_faces = out_faces.clone();
        out_faces
    }
}
