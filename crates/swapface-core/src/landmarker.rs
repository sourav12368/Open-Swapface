use std::collections::HashMap;
use std::f32::consts::PI;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32, DetectedFace};
use crate::error::Result;
use crate::imgproc::{
    align_face, get_reference_landmarks, weighted_umeyama_2d, Affine2x3, AlignTemplate, ImageBgr,
};
use crate::vram::LoadedSession;

/// Region-specific IOD-normalized One-Euro profiles: (start, end, min_cutoff_base, beta_norm_base, spike_iod).
const LANDMARK_REGIONS: &[(usize, usize, f32, f32, f32)] = &[
    (0, 17, 0.85, 0.90, 0.16),  // Jawline & contour
    (17, 27, 1.25, 1.40, 0.22), // Eyebrows
    (27, 36, 1.00, 1.00, 0.16), // Nose bridge & nostrils
    (36, 48, 1.50, 2.60, 0.28), // Eyes
    (48, 68, 1.45, 2.40, 0.32), // Lips
];

/// Canonical FFHQ similarity matrix from 5-pt landmarks into `[0, size]` using weighted Umeyama `[1.20, 1.20, 1.00, 0.80, 0.80]`.
fn canonical_ffhq_affine(kps5: &[[f32; 2]; 5], size: f32) -> Affine2x3 {
    let dst = get_reference_landmarks(1, AlignTemplate::Ffhq512)
        .map(|[x, y]| [x * size, y * size]);
    let weights = [1.20f32, 1.20, 1.00, 0.80, 0.80];
    weighted_umeyama_2d(kps5, &dst, Some(&weights)).unwrap_or_else(|| {
        let min_x = kps5.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let max_x = kps5.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = kps5.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_y = kps5.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let span = ((max_x - min_x).max(max_y - min_y) * 2.8).max(16.0);
        let s = size / span;
        let half = size * 0.5;
        Affine2x3::from_rows([s, 0.0, half - cx * s], [0.0, s, half - cy * s])
    })
}

/// Synthesize plausible 68-pt facial landmarks from 5-pt keypoints as fallback.
pub fn estimate_68_from_5(kps5: &[[f32; 2]; 5]) -> Vec<[f32; 2]> {
    let [le, re, nose, lm, rm] = *kps5;
    let eye_mid = [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5];
    let eye_vec = [re[0] - le[0], re[1] - le[1]];
    let eye_dist = eye_vec[0].hypot(eye_vec[1]).max(4.0);
    let ux = [eye_vec[0] / eye_dist, eye_vec[1] / eye_dist];
    let uy = [-ux[1], ux[0]];

    let mouth_mid = [(lm[0] + rm[0]) * 0.5, (lm[1] + rm[1]) * 0.5];
    let face_h = (mouth_mid[0] - eye_mid[0])
        .hypot(mouth_mid[1] - eye_mid[1])
        .mul_add(1.45, 0.0)
        .max(eye_dist);

    let mut out = vec![[0.0f32; 2]; 68];

    // 0..16: jawline contour
    let chin = [
        mouth_mid[0] + uy[0] * (face_h * 0.36),
        mouth_mid[1] + uy[1] * (face_h * 0.36),
    ];
    let left_temple = [
        le[0] - ux[0] * (eye_dist * 0.68) - uy[0] * (face_h * 0.05),
        le[1] - ux[1] * (eye_dist * 0.68) - uy[1] * (face_h * 0.05),
    ];
    let right_temple = [
        re[0] + ux[0] * (eye_dist * 0.68) - uy[0] * (face_h * 0.05),
        re[1] + ux[1] * (eye_dist * 0.68) - uy[1] * (face_h * 0.05),
    ];
    let ctrl_l = [
        lm[0] - ux[0] * (eye_dist * 0.42) + uy[0] * (face_h * 0.16),
        lm[1] - ux[1] * (eye_dist * 0.42) + uy[1] * (face_h * 0.16),
    ];
    let ctrl_r = [
        rm[0] + ux[0] * (eye_dist * 0.42) + uy[0] * (face_h * 0.16),
        rm[1] + ux[1] * (eye_dist * 0.42) + uy[1] * (face_h * 0.16),
    ];
    for i in 0..17 {
        let t = i as f32 / 16.0;
        if t <= 0.5 {
            let u = t * 2.0;
            let a = (1.0 - u) * (1.0 - u);
            let b = 2.0 * (1.0 - u) * u;
            let c = u * u;
            out[i] = [
                a * left_temple[0] + b * ctrl_l[0] + c * chin[0],
                a * left_temple[1] + b * ctrl_l[1] + c * chin[1],
            ];
        } else {
            let u = (t - 0.5) * 2.0;
            let a = (1.0 - u) * (1.0 - u);
            let b = 2.0 * (1.0 - u) * u;
            let c = u * u;
            out[i] = [
                a * chin[0] + b * ctrl_r[0] + c * right_temple[0],
                a * chin[1] + b * ctrl_r[1] + c * right_temple[1],
            ];
        }
    }

    // 17..26 eyebrows
    for i in 0..5 {
        let frac = (i as f32 - 2.0) * 0.22;
        let arch = face_h * (0.20 + 0.03 * (1.0 - frac.abs()));
        out[17 + i] = [
            le[0] + ux[0] * (eye_dist * frac) - uy[0] * arch,
            le[1] + ux[1] * (eye_dist * frac) - uy[1] * arch,
        ];
        out[22 + i] = [
            re[0] + ux[0] * (eye_dist * frac) - uy[0] * arch,
            re[1] + ux[1] * (eye_dist * frac) - uy[1] * arch,
        ];
    }

    // 27..35 nose
    for i in 0..4 {
        let t = i as f32 / 3.0;
        out[27 + i] = [
            eye_mid[0] + (nose[0] - eye_mid[0]) * t,
            eye_mid[1] + (nose[1] - eye_mid[1]) * t,
        ];
    }
    for i in 0..5 {
        let frac = (i as f32 - 2.0) * 0.13;
        out[31 + i] = [
            nose[0] + ux[0] * (eye_dist * frac) + uy[0] * (face_h * 0.05),
            nose[1] + ux[1] * (eye_dist * frac) + uy[1] * (face_h * 0.05),
        ];
    }

    // 36..47 eyes
    let erx = eye_dist * 0.16;
    let ery = eye_dist * 0.08;
    let eye_angles = [PI, 0.72 * PI, 0.28 * PI, 0.0, -0.28 * PI, -0.72 * PI];
    for (base, center) in [(36, le), (42, re)] {
        for (j, &ang) in eye_angles.iter().enumerate() {
            let ca = ang.cos();
            let sa = ang.sin();
            out[base + j] = [
                center[0] + ux[0] * (erx * ca) - uy[0] * (ery * sa),
                center[1] + ux[1] * (erx * ca) - uy[1] * (ery * sa),
            ];
        }
    }

    // 48..67 mouth
    let mw = (rm[0] - lm[0]).hypot(rm[1] - lm[1]).max(4.0);
    let mh = mw * 0.26;
    for j in 0..12 {
        let ang = PI - (2.0 * PI * j as f32 / 12.0);
        out[48 + j] = [
            mouth_mid[0] + ux[0] * (mw * 0.52 * ang.cos()) - uy[0] * (mh * ang.sin()),
            mouth_mid[1] + ux[1] * (mw * 0.52 * ang.cos()) - uy[1] * (mh * ang.sin()),
        ];
    }
    for j in 0..8 {
        let ang = PI - (2.0 * PI * j as f32 / 8.0);
        out[60 + j] = [
            mouth_mid[0] + ux[0] * (mw * 0.34 * ang.cos()) - uy[0] * (mh * 0.45 * ang.sin()),
            mouth_mid[1] + ux[1] * (mw * 0.34 * ang.cos()) - uy[1] * (mh * 0.45 * ang.sin()),
        ];
    }
    out
}

/// Reject anatomical outliers, repair low-confidence points, and smooth jawline spikes.
pub fn sanitize_landmarks_68(
    pts68: &[[f32; 2]],
    kps5: &[[f32; 2]; 5],
    confidences: Option<&[f32]>,
) -> Vec<[f32; 2]> {
    let ref_img = estimate_68_from_5(kps5);
    if pts68.len() < 68 {
        return ref_img;
    }

    let m_canon = canonical_ffhq_affine(kps5, 1.0);
    let Some(m_inv) = m_canon.invert() else {
        return ref_img;
    };

    let mut pts_c = m_canon.transform_points(&pts68[..68]);
    let ref_c = m_canon.transform_points(&ref_img);
    let conf: Vec<f32> = match confidences {
        Some(c) if c.len() >= 68 => c[..68].iter().map(|&v| v.clamp(0.0, 1.0)).collect(),
        _ => vec![1.0f32; 68],
    };

    let mut invalid_count = 0usize;
    for i in 0..68 {
        let [x, y] = pts_c[i];
        let bad = !x.is_finite()
            || !y.is_finite()
            || x < -0.18
            || x > 1.18
            || y < -0.18
            || y > 1.22;
        if bad {
            pts_c[i] = ref_c[i];
            invalid_count += 1;
        }
    }

    let mean_x = pts_c.iter().map(|p| p[0]).sum::<f32>() / 68.0;
    let mean_y = pts_c.iter().map(|p| p[1]).sum::<f32>() / 68.0;
    let std_x = (pts_c
        .iter()
        .map(|p| (p[0] - mean_x).powi(2))
        .sum::<f32>()
        / 68.0)
        .sqrt();
    let std_y = (pts_c
        .iter()
        .map(|p| (p[1] - mean_y).powi(2))
        .sum::<f32>()
        / 68.0)
        .sqrt();
    if 0.5 * (std_x + std_y) < 0.04 || invalid_count > 24 {
        return ref_img;
    }

    let mean_slice = |sl: &[[f32; 2]]| -> [f32; 2] {
        let n = sl.len() as f32;
        [
            sl.iter().map(|p| p[0]).sum::<f32>() / n,
            sl.iter().map(|p| p[1]).sum::<f32>() / n,
        ]
    };
    let pred_anchors = [
        mean_slice(&pts_c[36..42]),
        mean_slice(&pts_c[42..48]),
        pts_c[30],
        pts_c[48],
        pts_c[54],
    ];
    let kps5_c = m_canon.transform_points(kps5);
    let mut anchor_errs: Vec<f32> = (0..5)
        .map(|i| (pred_anchors[i][0] - kps5_c[i][0]).hypot(pred_anchors[i][1] - kps5_c[i][1]))
        .collect();
    anchor_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if anchor_errs[2] > 0.16 {
        return ref_img;
    }

    const REGION_RADII: &[(usize, usize, f32)] = &[
        (0, 17, 0.145),
        (17, 27, 0.115),
        (27, 36, 0.100),
        (36, 48, 0.055),
        (48, 68, 0.140),
    ];
    for &(start, end, base_r) in REGION_RADII {
        for i in start..end {
            let dx = pts_c[i][0] - ref_c[i][0];
            let dy = pts_c[i][1] - ref_c[i][1];
            let d = dx.hypot(dy);
            let c_val = conf[i];
            let r_lim = if c_val < 0.06 {
                base_r * (0.45 + 0.55 * (c_val / 0.06).min(1.0))
            } else {
                base_r
            };
            if d > r_lim && d > 1e-6 {
                let s = r_lim / d;
                pts_c[i] = [ref_c[i][0] + dx * s, ref_c[i][1] + dy * s];
            }
        }
    }

    // Jawline contour smoothness
    let jaw_snap: Vec<[f32; 2]> = pts_c[0..17].to_vec();
    for i in 1..16 {
        let mid_x = 0.5 * (jaw_snap[i - 1][0] + jaw_snap[i + 1][0]);
        let mid_y = 0.5 * (jaw_snap[i - 1][1] + jaw_snap[i + 1][1]);
        let sx = pts_c[i][0] - mid_x;
        let sy = pts_c[i][1] - mid_y;
        let slen = sx.hypot(sy);
        if slen > 0.062 {
            let scale = 0.062 / slen;
            pts_c[i] = [
                mid_x + sx * scale * 0.6 + sx * 0.4,
                mid_y + sy * scale * 0.6 + sy * 0.4,
            ];
        }
    }

    // Eyelid & inner-lip topology sanity
    for &(up_i, lo_i) in &[
        (37usize, 41usize),
        (38, 40),
        (43, 47),
        (44, 46),
        (61, 67),
        (62, 66),
        (63, 65),
    ] {
        if pts_c[up_i][1] > pts_c[lo_i][1] - 0.002 {
            let err_up = (pts_c[up_i][0] - ref_c[up_i][0]).hypot(pts_c[up_i][1] - ref_c[up_i][1]);
            let err_lo = (pts_c[lo_i][0] - ref_c[lo_i][0]).hypot(pts_c[lo_i][1] - ref_c[lo_i][1]);
            if err_up > err_lo * 1.5 {
                pts_c[up_i][1] = (pts_c[lo_i][1] - 0.002).min(ref_c[up_i][1]);
            } else if err_lo > err_up * 1.5 {
                pts_c[lo_i][1] = (pts_c[up_i][1] + 0.002).max(ref_c[lo_i][1]);
            } else {
                let mid_y = 0.5 * (pts_c[up_i][1] + pts_c[lo_i][1]);
                pts_c[up_i][1] = mid_y - 0.001;
                pts_c[lo_i][1] = mid_y + 0.001;
            }
        }
    }

    m_inv.transform_points(&pts_c)
}

#[derive(Clone, Debug)]
struct LandmarkSlot {
    last_pts: Vec<[f32; 2]>,
    vel_pts: Vec<[f32; 2]>,
    last_t: f64,
}

/// Region-adaptive IOD-normalized One-Euro landmark smoother keyed by persistent `track_id: u64`.
#[derive(Debug, Default)]
pub struct LandmarkTemporalSmoother {
    slots: HashMap<u64, LandmarkSlot>,
    seq: u64,
}

impl LandmarkTemporalSmoother {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.slots.clear();
        self.seq = 0;
    }

    pub fn smooth(
        &mut self,
        track_id: u64,
        pts68: &[[f32; 2]],
        kps5: Option<&[[f32; 2]; 5]>,
        smoothing: f32,
        timestamp_s: Option<f64>,
    ) -> Vec<[f32; 2]> {
        if pts68.len() < 68 {
            return pts68.to_vec();
        }
        let s = smoothing.clamp(0.0, 0.98);
        self.seq += 1;
        let now = timestamp_s.unwrap_or(self.seq as f64 * (1.0 / 30.0));
        let curr = pts68[..68].to_vec();

        let iod = if let Some(k5) = kps5 {
            (k5[1][0] - k5[0][0]).hypot(k5[1][1] - k5[0][1]).max(8.0)
        } else {
            let le = [
                curr[36..42].iter().map(|p| p[0]).sum::<f32>() / 6.0,
                curr[36..42].iter().map(|p| p[1]).sum::<f32>() / 6.0,
            ];
            let re = [
                curr[42..48].iter().map(|p| p[0]).sum::<f32>() / 6.0,
                curr[42..48].iter().map(|p| p[1]).sum::<f32>() / 6.0,
            ];
            (re[0] - le[0]).hypot(re[1] - le[1]).max(8.0)
        };

        if s <= 0.01 {
            self.slots.insert(
                track_id,
                LandmarkSlot {
                    last_pts: curr.clone(),
                    vel_pts: vec![[0.0, 0.0]; 68],
                    last_t: now,
                },
            );
            return curr;
        }

        let Some(prev) = self.slots.get_mut(&track_id) else {
            self.slots.insert(
                track_id,
                LandmarkSlot {
                    last_pts: curr.clone(),
                    vel_pts: vec![[0.0, 0.0]; 68],
                    last_t: now,
                },
            );
            return curr;
        };

        // Scene cut / large framing jump snap
        let mut jump_dists = [0.0f32; 21];
        for (idx, p_i) in (27..48).enumerate() {
            jump_dists[idx] = (curr[p_i][0] - prev.last_pts[p_i][0])
                .hypot(curr[p_i][1] - prev.last_pts[p_i][1]);
        }
        let mean_jump = jump_dists.iter().sum::<f32>() / 21.0;
        if mean_jump > iod * 0.45 {
            prev.last_pts = curr.clone();
            prev.vel_pts.fill([0.0, 0.0]);
            prev.last_t = now;
            return curr;
        }

        let dt = ((now - prev.last_t) as f32).max(1e-3);
        prev.last_t = now;

        // Rigid translation estimate from interior anchors 27..48
        let mut rdx: Vec<f32> = (27..48)
            .map(|i| curr[i][0] - prev.last_pts[i][0])
            .collect();
        let mut rdy: Vec<f32> = (27..48)
            .map(|i| curr[i][1] - prev.last_pts[i][1])
            .collect();
        rdx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        rdy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let rig_x = rdx[10];
        let rig_y = rdy[10];

        let gain = ((1.0 - s) / 0.35).max(0.18);
        let r_d = 2.0 * PI * 1.2 * dt;
        let a_d = r_d / (r_d + 1.0);

        let mut out = vec![[0.0f32; 2]; 68];
        for &(start, end, min_cut_base, beta_base, spike_iod) in LANDMARK_REGIONS {
            let spike_lim = iod * spike_iod;
            let min_cut = min_cut_base * gain;
            let beta_norm = beta_base * gain;

            for i in start..end {
                let pred_x = prev.last_pts[i][0] + rig_x;
                let pred_y = prev.last_pts[i][1] + rig_y;
                let mut rx = curr[i][0];
                let mut ry = curr[i][1];
                let disp = (rx - pred_x).hypot(ry - pred_y);
                if disp > spike_lim {
                    let k = spike_lim / disp.max(1e-5);
                    rx = pred_x + (rx - pred_x) * k;
                    ry = pred_y + (ry - pred_y) * k;
                }

                let dx = (rx - prev.last_pts[i][0]) / dt;
                let dy = (ry - prev.last_pts[i][1]) / dt;
                let dx_hat = a_d * dx + (1.0 - a_d) * prev.vel_pts[i][0];
                let dy_hat = a_d * dy + (1.0 - a_d) * prev.vel_pts[i][1];
                let vel_norm = dx_hat.hypot(dy_hat) / iod;

                let cutoff = min_cut + beta_norm * vel_norm;
                let r = 2.0 * PI * cutoff * dt;
                let alpha = r / (r + 1.0);
                out[i] = [
                    alpha * rx + (1.0 - alpha) * prev.last_pts[i][0],
                    alpha * ry + (1.0 - alpha) * prev.last_pts[i][1],
                ];
                prev.vel_pts[i] = [dx_hat, dy_hat];
            }
        }
        prev.last_pts = out.clone();
        out
    }
}

/// Subpixel quadratic heatmap peak refinement on `[68, H, W]` heatmaps (e.g. `2dfan4` `[1, 68, 64, 64]`).
fn subpixel_heatmap_peaks(heatmaps: &[f32], hm_h: usize, hm_w: usize) -> (Vec<[f32; 2]>, Vec<f32>) {
    let plane = hm_h * hm_w;
    let n_pts = (heatmaps.len() / plane.max(1)).min(68);
    let mut pts = Vec::with_capacity(n_pts);
    let mut scores = Vec::with_capacity(n_pts);

    for k in 0..n_pts {
        let hm = &heatmaps[k * plane..(k + 1) * plane];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in hm.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut fx = (best_i % hm_w) as f32;
        let mut fy = (best_i / hm_w) as f32;
        let ix = fx as usize;
        let iy = fy as usize;
        if ix >= 1 && ix + 1 < hm_w && iy >= 1 && iy + 1 < hm_h {
            let vc = hm[iy * hm_w + ix];
            let vl = hm[iy * hm_w + (ix - 1)];
            let vr = hm[iy * hm_w + (ix + 1)];
            let vt = hm[(iy - 1) * hm_w + ix];
            let vb = hm[(iy + 1) * hm_w + ix];
            let denom_x = 2.0 * vc - vl - vr;
            let denom_y = 2.0 * vc - vt - vb;
            if denom_x.abs() > 1e-5 {
                fx += (0.5 * (vr - vl) / denom_x).clamp(-0.5, 0.5);
            }
            if denom_y.abs() > 1e-5 {
                fy += (0.5 * (vb - vt) / denom_y).clamp(-0.5, 0.5);
            }
        }
        pts.push([fx, fy]);
        scores.push(best_v.clamp(0.0, 1.0));
    }
    (pts, scores)
}

/// 68-pt facial landmarker supporting `fan_68_5` (video/live fast path), `2dfan4` (subpixel heatmaps),
/// anatomical fallback, `sanitize_landmarks_68`, and per-`track_id` One-Euro smoothing.
#[derive(Debug, Default)]
pub struct FaceLandmarker {
    smoother: LandmarkTemporalSmoother,
}

impl FaceLandmarker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_temporal(&mut self) {
        self.smoother.reset();
    }

    pub fn predict_68(
        &mut self,
        loaded: Option<&LoadedSession>,
        image: &ImageBgr,
        face: &DetectedFace,
        smoothing: f32,
        use_temporal: bool,
        timestamp_s: Option<f64>,
    ) -> Result<Vec<[f32; 2]>> {
        let (raw_pts, conf) = match loaded {
            None => (estimate_68_from_5(&face.kps5), None),
            Some(sess) => {
                let rank = sess
                    .primary_input()
                    .map(|i| i.shape.len())
                    .unwrap_or(4);
                if rank == 3 {
                    (self.run_fan_68_5(sess, &face.kps5)?, None)
                } else {
                    self.run_2dfan4(sess, image, face)?
                }
            }
        };

        let clean = sanitize_landmarks_68(&raw_pts, &face.kps5, conf.as_deref());
        if use_temporal {
            if let Some(tid) = face.track_id {
                return Ok(self.smoother.smooth(
                    tid,
                    &clean,
                    Some(&face.kps5),
                    smoothing,
                    timestamp_s,
                ));
            }
        }
        Ok(clean)
    }

    fn run_fan_68_5(&self, loaded: &LoadedSession, kps5: &[[f32; 2]; 5]) -> Result<Vec<[f32; 2]>> {
        let m_aff = canonical_ffhq_affine(kps5, 256.0);
        let kps_256 = m_aff.transform_points(kps5);
        let mut flat = Vec::with_capacity(10);
        for [x, y] in kps_256 {
            flat.push(x / 256.0);
            flat.push(y / 256.0);
        }
        let inp_meta = loaded.primary_input().unwrap();
        let inp_val = make_input_value_f32_or_f16(&[1, 5, 2], flat, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };
        let (_, out_data) = &outputs[0];
        let mut pts68 = Vec::with_capacity(68);
        let mut max_coord = 0.0f32;
        for chunk in out_data.chunks_exact(2).take(68) {
            max_coord = max_coord.max(chunk[0].abs()).max(chunk[1].abs());
            pts68.push([chunk[0], chunk[1]]);
        }
        let scale = if max_coord <= 2.0 {
            256.0
        } else if max_coord <= 68.0 {
            4.0
        } else {
            1.0
        };
        for p in &mut pts68 {
            p[0] *= scale;
            p[1] *= scale;
        }
        let m_inv = m_aff.invert().unwrap_or_else(Affine2x3::identity);
        Ok(m_inv.transform_points(&pts68))
    }

    fn run_2dfan4(
        &self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        face: &DetectedFace,
    ) -> Result<(Vec<[f32; 2]>, Option<Vec<f32>>)> {
        let inp_meta = loaded.primary_input().unwrap();
        let size = if inp_meta.shape.len() == 4 && inp_meta.shape[2] > 0 {
            inp_meta.shape[2] as usize
        } else {
            256
        };
        let (aligned, affine_m) = align_face(image, &face.kps5, size, AlignTemplate::Ffhq512, None);

        let plane = size * size;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let inv_255 = 1.0 / 255.0;
        for (i, px) in aligned.data.chunks_exact(3).enumerate() {
            c0[i] = px[2] as f32 * inv_255;
            c1[i] = px[1] as f32 * inv_255;
            c2[i] = px[0] as f32 * inv_255;
        }

        let inp_val = make_input_value_f32_or_f16(&[1, 3, size, size], nchw, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };

        // Prefer 4D [1, 68, 64, 64] heatmaps with subpixel quadratic peak refinement if present
        let hm_out = outputs
            .iter()
            .find(|(shape, _)| shape.len() == 4 && shape[1] >= 68);
        let (pts68, conf) = if let Some((shape, data)) = hm_out {
            let hm_h = shape[2];
            let hm_w = shape[3];
            let (mut raw_pts, peak_scores) = subpixel_heatmap_peaks(data, hm_h, hm_w);
            let sx = size as f32 / hm_w as f32;
            let sy = size as f32 / hm_h as f32;
            for p in &mut raw_pts {
                p[0] *= sx;
                p[1] *= sy;
            }
            (raw_pts, Some(peak_scores))
        } else {
            let (shape, data) = &outputs[0];
            let stride = if shape.len() == 3 && shape[2] >= 3 {
                shape[2]
            } else if shape.len() == 3 && shape[2] >= 2 {
                2
            } else {
                2
            };
            let mut raw_pts = Vec::with_capacity(68);
            let mut scores = Vec::with_capacity(68);
            let mut max_coord = 0.0f32;
            for chunk in data.chunks_exact(stride).take(68) {
                max_coord = max_coord.max(chunk[0].abs()).max(chunk[1].abs());
                raw_pts.push([chunk[0], chunk[1]]);
                if stride >= 3 {
                    scores.push(chunk[2].clamp(0.0, 1.0));
                }
            }
            let scale = if max_coord <= 2.0 {
                size as f32
            } else if max_coord <= 68.0 {
                size as f32 / 64.0
            } else {
                1.0
            };
            for p in &mut raw_pts {
                p[0] *= scale;
                p[1] *= scale;
            }
            (
                raw_pts,
                if scores.len() == 68 { Some(scores) } else { None },
            )
        };

        let m_inv = affine_m.invert().unwrap_or_else(Affine2x3::identity);
        Ok((m_inv.transform_points(&pts68), conf))
    }
}
