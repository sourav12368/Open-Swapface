use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};
use ort::session::SessionInputValue;

use rayon::prelude::*;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32, DetectedFace};
use crate::error::Result;
use crate::imgproc::{
    align_face, apply_color_transfer, estimate_affine_2d, resize_bgr, resize_mask,
    weighted_umeyama_2d, Affine2x3, AlignTemplate, BorderMode, ImageBgr, ImageF32, Interpolation,
    MaskF32,
};
use crate::masker::{
    build_elliptical_mask, build_mouth_preserve_mask, fast_bgr_to_lab_f32,
    fast_extrapolate_border_colors, fast_gaussian_blur_channels, fast_gaussian_blur_mask,
    fast_lab_f32_to_bgr, fast_morph_rect, fast_remap_bgr, fast_remap_mask, fast_resize_f32,
    fast_warp_affine_bgr, fast_warp_affine_mask, verify_hyperswap_mask, BisenetRegions, FaceMasker,
};
use crate::schemas::{BlendMode, ColorTransferMode, MaskMode, SwapParams};
use crate::vram::LoadedSession;

const HAIR_POSE_ANCHORS: &[usize] = &[
    0, 2, 4, 8, 12, 14, 16, 17, 19, 21, 22, 24, 26, 27, 30, 36, 45,
];

/// Compute signed yaw/pitch/roll proxy angles in degrees from 68-pt landmarks.
use crate::profiling::StageLap;

fn signed_pose_deg_from_68(pts: &[[f32; 2]]) -> (f32, f32, f32) {
    if pts.len() < 68 {
        return (0.0, 0.0, 0.0);
    }
    let mean_slice = |sl: &[[f32; 2]]| -> [f32; 2] {
        let n = sl.len().max(1) as f32;
        [
            sl.iter().map(|p| p[0]).sum::<f32>() / n,
            sl.iter().map(|p| p[1]).sum::<f32>() / n,
        ]
    };
    let le = mean_slice(&pts[36..42]);
    let re = mean_slice(&pts[42..48]);
    let nose = pts[30];
    let lm = pts[48];
    let rm = pts[54];

    let eye_vec = [re[0] - le[0], re[1] - le[1]];
    let eye_dist = eye_vec[0].hypot(eye_vec[1]).max(1e-3);
    let roll_deg = eye_vec[1].atan2(eye_vec[0]).to_degrees();

    let ux = [eye_vec[0] / eye_dist, eye_vec[1] / eye_dist];
    let uy = [-ux[1], ux[0]];
    let eye_mid = [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5];
    let mouth_mid = [(lm[0] + rm[0]) * 0.5, (lm[1] + rm[1]) * 0.5];

    let nose_dx = nose[0] - eye_mid[0];
    let nose_dy = nose[1] - eye_mid[1];
    let nose_x = (nose_dx * ux[0] + nose_dy * ux[1]) / eye_dist;
    let yaw_deg = (nose_x * 90.0).clamp(-65.0, 65.0);

    let em_dx = mouth_mid[0] - eye_mid[0];
    let em_dy = mouth_mid[1] - eye_mid[1];
    let em_dist = (em_dx * uy[0] + em_dy * uy[1]).max(1e-3);
    let nose_y = (nose_dx * uy[0] + nose_dy * uy[1]) / em_dist;
    let pitch_deg = ((nose_y - 0.52) * 80.0).clamp(-55.0, 55.0);

    (yaw_deg, pitch_deg, roll_deg)
}

/// Out-of-plane (yaw + pitch) pose divergence in degrees between two 68-pt landmark sets.
pub fn pose_delta_degrees_68(src68: &[[f32; 2]], tgt68: &[[f32; 2]]) -> f32 {
    let (sy, sp, _) = signed_pose_deg_from_68(src68);
    let (ty, tp, _) = signed_pose_deg_from_68(tgt68);
    (sy - ty).hypot(sp - tp)
}

/// Deformation-free 68-pt facial structure warp map:
/// - Similarity-aligns source 68-pt onto target interior eye/nose anchors (`27..48`).
/// - Pins inner eyes (`36..48`), nose (`27..36`), mouth (`48..68`), and upper temples (`0,1,15,16`) rigidly at `0.0`.
/// - Caps outer jaw/cheek RBF displacement at `<= min(0.03 * size, strength * 0.04 * size)`.
/// - Attenuates smoothly above `18°` out-of-plane pose delta (`18°..30° -> 1.0..0.0`).
pub fn compute_structure_warp_map(
    w: usize,
    h: usize,
    target_kps68: &[[f32; 2]],
    source_kps68: &[[f32; 2]],
    strength: f32,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let alpha = strength.clamp(0.0, 1.0);
    if alpha <= 0.01 || w < 16 || h < 16 || target_kps68.len() < 68 || source_kps68.len() < 68 {
        return None;
    }

    let pose_delta = pose_delta_degrees_68(source_kps68, target_kps68);
    let pose_atten = if pose_delta <= 18.0 {
        1.0
    } else {
        (1.0 - (pose_delta - 18.0) / 12.0).clamp(0.0, 1.0)
    };
    if pose_atten <= 0.01 {
        return None;
    }

    let tgt = &target_kps68[..68];
    let src = &source_kps68[..68];
    let size = w.min(h) as f32;

    let m_align = weighted_umeyama_2d(&src[27..48], &tgt[27..48], None)?;
    let src_aligned = m_align.transform_points(src);

    // Rigidly pin all inner eyes (36..48), nose (27..36), mouth (48..68), upper temples (0,1,15,16), and collar
    let mut ctrl_pts: Vec<[f32; 2]> = Vec::with_capacity(72);
    let mut ctrl_delta: Vec<[f32; 2]> = Vec::with_capacity(72);

    let max_shift = (0.03 * size).min(alpha * 0.04 * size) * pose_atten;
    if max_shift < 0.25 {
        return None;
    }

    let m_w = (tgt[54][0] - tgt[48][0])
        .hypot(tgt[54][1] - tgt[48][1])
        .max(1.0);
    let m_h = 0.5
        * ((tgt[62][0] - tgt[66][0]).hypot(tgt[62][1] - tgt[66][1])
            + (tgt[63][0] - tgt[65][0]).hypot(tgt[63][1] - tgt[65][1]));
    let lip_open = m_h / m_w;
    let up_chin_limit = if lip_open > 0.12 {
        -size * 0.004
    } else {
        -size * 0.010
    };

    let mut max_abs_delta = 0.0f32;
    for i in 0..27usize {
        ctrl_pts.push(tgt[i]);
        if matches!(i, 0 | 1 | 15 | 16) {
            // Pin upper temples rigidly
            ctrl_delta.push([0.0, 0.0]);
            continue;
        }
        let mut dx = (src_aligned[i][0] - tgt[i][0]) * (alpha * pose_atten * 0.55);
        let mut dy = (src_aligned[i][1] - tgt[i][1]) * (alpha * pose_atten * 0.55);
        if i == 2 || i == 14 {
            dx *= 0.45;
            dy *= 0.45;
        }
        dx = dx.clamp(-max_shift, max_shift);
        dy = dy.clamp(-max_shift, max_shift);
        if (4..=12).contains(&i) {
            dy = dy.clamp(up_chin_limit, max_shift);
        }
        if (6..=10).contains(&i) {
            dy *= 0.25;
        }
        max_abs_delta = max_abs_delta.max(dx.abs()).max(dy.abs());
        ctrl_delta.push([dx, dy]);
    }

    if max_abs_delta < 0.35 {
        return None;
    }

    // Rigid 0.0 pins for ALL inner facial features (nose 27..36, eyes 36..48, mouth 48..68)
    for i in 27..68usize {
        ctrl_pts.push(tgt[i]);
        ctrl_delta.push([0.0, 0.0]);
    }
    let chin_pt = tgt[8];
    for col in [
        [tgt[4][0].max(0.0), (chin_pt[1] + size * 0.11).min((h - 1) as f32)],
        [chin_pt[0], (chin_pt[1] + size * 0.10).min((h - 1) as f32)],
        [tgt[12][0].min((w - 1) as f32), (chin_pt[1] + size * 0.11).min((h - 1) as f32)],
    ] {
        ctrl_pts.push(col);
        ctrl_delta.push([0.0, 0.0]);
    }

    // Evaluate RBF on 64x64 coarse grid and bilinearly upsample
    let grid_n = 64usize;
    let inv_sigma2 = 1.0 / (2.0 * (size * 0.14).powi(2));
    let mut disp_coarse = vec![[0.0f32; 2]; grid_n * grid_n];
    let fw_m1 = (w - 1) as f32;
    let fh_m1 = (h - 1) as f32;
    let bx_den = (w as f32 * 0.10).max(1.0);
    let by_den = (h as f32 * 0.10).max(1.0);
    let chin_fade_den = (size * 0.06).max(1.0);

    for gy in 0..grid_n {
        let py = (gy as f32 / (grid_n - 1) as f32) * fh_m1;
        let by = py.min(fh_m1 - py) / by_den;
        let below_chin = ((chin_pt[1] + size * 0.03 - py) / chin_fade_den).clamp(0.0, 1.0);
        for gx in 0..grid_n {
            let px = (gx as f32 / (grid_n - 1) as f32) * fw_m1;
            let bx = px.min(fw_m1 - px) / bx_den;
            let border_fade = bx.min(by).clamp(0.0, 1.0) * below_chin;
            if border_fade <= 1e-4 {
                continue;
            }
            let mut sum_w = 1e-5f32;
            let mut acc_x = 0.0f32;
            let mut acc_y = 0.0f32;
            for (cp, cd) in ctrl_pts.iter().zip(ctrl_delta.iter()) {
                let dx = px - cp[0];
                let dy = py - cp[1];
                let w_rbf = (-(dx * dx + dy * dy) * inv_sigma2).exp();
                sum_w += w_rbf;
                acc_x += w_rbf * cd[0];
                acc_y += w_rbf * cd[1];
            }
            disp_coarse[gy * grid_n + gx] = [
                (acc_x / sum_w) * border_fade,
                (acc_y / sum_w) * border_fade,
            ];
        }
    }

    let mut map_x = vec![0.0f32; w * h];
    let mut map_y = vec![0.0f32; w * h];
    let sx_step = (grid_n - 1) as f32 / fw_m1.max(1.0);
    let sy_step = (grid_n - 1) as f32 / fh_m1.max(1.0);

    for y in 0..h {
        let gy_f = y as f32 * sy_step;
        let gy0 = (gy_f.floor() as usize).min(grid_n - 2);
        let fy = gy_f - gy0 as f32;
        for x in 0..w {
            let gx_f = x as f32 * sx_step;
            let gx0 = (gx_f.floor() as usize).min(grid_n - 2);
            let fx = gx_f - gx0 as f32;

            let d00 = disp_coarse[gy0 * grid_n + gx0];
            let d10 = disp_coarse[gy0 * grid_n + (gx0 + 1)];
            let d01 = disp_coarse[(gy0 + 1) * grid_n + gx0];
            let d11 = disp_coarse[(gy0 + 1) * grid_n + (gx0 + 1)];

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let dx = d00[0] * w00 + d10[0] * w10 + d01[0] * w01 + d11[0] * w11;
            let dy = d00[1] * w00 + d10[1] * w10 + d01[1] * w01 + d11[1] * w11;
            let idx = y * w + x;
            map_x[idx] = x as f32 - dx;
            map_y[idx] = y as f32 - dy;
        }
    }

    Some((map_x, map_y))
}

/// Synthesize extra forehead & crown dome anchors above the brows for pose-aware TPS hair warping.
fn add_crown_anchors(kps68: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut anchors: Vec<[f32; 2]> = HAIR_POSE_ANCHORS.iter().map(|&i| kps68[i]).collect();
    let le = kps68[36];
    let re = kps68[45];
    let eye_vec = [re[0] - le[0], re[1] - le[1]];
    let eye_dist = eye_vec[0].hypot(eye_vec[1]).max(12.0);
    let ux = [eye_vec[0] / eye_dist, eye_vec[1] / eye_dist];
    let up = [ux[1], -ux[0]]; // upward normal in Y-down image space

    let brow_mid = [
        (kps68[21][0] + kps68[22][0]) * 0.5,
        (kps68[21][1] + kps68[22][1]) * 0.5,
    ];
    let brow_l = kps68[17];
    let brow_r = kps68[26];

    // Forehead & crown dome anchors (clamped smoothly in 512x512 space)
    let h_mid = eye_dist * 0.72;
    let h_side = eye_dist * 0.56;
    anchors.push([brow_mid[0] + up[0] * h_mid, brow_mid[1] + up[1] * h_mid]);
    anchors.push([brow_l[0] + up[0] * h_side - ux[0] * eye_dist * 0.12, brow_l[1] + up[1] * h_side - ux[1] * eye_dist * 0.12]);
    anchors.push([brow_r[0] + up[0] * h_side + ux[0] * eye_dist * 0.12, brow_r[1] + up[1] * h_side + ux[1] * eye_dist * 0.12]);
    anchors.push([
        brow_mid[0] + up[0] * (eye_dist * 1.10),
        brow_mid[1] + up[1] * (eye_dist * 1.10),
    ]);
    anchors
}

/// Solve regularized 2D Thin-Plate Spline (TPS) inverse warp `(dst -> src)` on a `64x64` grid
/// and upsample to `512x512` for pose-aware hair/skull warping without flat-plane detachment.
fn solve_tps_inverse_grid(
    dst_pts: &[[f32; 2]],
    src_pts: &[[f32; 2]],
    w: usize,
    h: usize,
    reg_lambda: f64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let n = dst_pts.len();
    if n < 6 || src_pts.len() != n {
        return None;
    }

    let dim = n + 3;
    let mut k_mat = DMatrix::<f64>::zeros(dim, dim);
    let mut bx = DVector::<f64>::zeros(dim);
    let mut by = DVector::<f64>::zeros(dim);

    let tps_kernel = |r2: f64| -> f64 {
        if r2 <= 1e-10 {
            0.0
        } else {
            r2 * r2.ln()
        }
    };

    for i in 0..n {
        let xi = dst_pts[i][0] as f64;
        let yi = dst_pts[i][1] as f64;
        for j in 0..n {
            if i == j {
                k_mat[(i, j)] = reg_lambda;
            } else {
                let dx = xi - dst_pts[j][0] as f64;
                let dy = yi - dst_pts[j][1] as f64;
                k_mat[(i, j)] = tps_kernel(dx * dx + dy * dy);
            }
        }
        k_mat[(i, n)] = 1.0;
        k_mat[(i, n + 1)] = xi;
        k_mat[(i, n + 2)] = yi;
        k_mat[(n, i)] = 1.0;
        k_mat[(n + 1, i)] = xi;
        k_mat[(n + 2, i)] = yi;

        bx[i] = src_pts[i][0] as f64;
        by[i] = src_pts[i][1] as f64;
    }

    let lu = k_mat.lu();
    let wx = lu.solve(&bx)?;
    let wy = lu.solve(&by)?;
    if wx.iter().any(|v| !v.is_finite()) || wy.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let grid_n = 64usize;
    let mut coarse_x = vec![0.0f32; grid_n * grid_n];
    let mut coarse_y = vec![0.0f32; grid_n * grid_n];
    let fw_m1 = (w - 1) as f64;
    let fh_m1 = (h - 1) as f64;

    for gy in 0..grid_n {
        let py = (gy as f64 / (grid_n - 1) as f64) * fh_m1;
        for gx in 0..grid_n {
            let px = (gx as f64 / (grid_n - 1) as f64) * fw_m1;
            let mut sx = wx[n] + wx[n + 1] * px + wx[n + 2] * py;
            let mut sy = wy[n] + wy[n + 1] * px + wy[n + 2] * py;
            for j in 0..n {
                let dx = px - dst_pts[j][0] as f64;
                let dy = py - dst_pts[j][1] as f64;
                let u = tps_kernel(dx * dx + dy * dy);
                sx += wx[j] * u;
                sy += wy[j] * u;
            }
            coarse_x[gy * grid_n + gx] = sx as f32;
            coarse_y[gy * grid_n + gx] = sy as f32;
        }
    }

    let mut map_x = vec![0.0f32; w * h];
    let mut map_y = vec![0.0f32; w * h];
    let sx_step = (grid_n - 1) as f32 / (w - 1).max(1) as f32;
    let sy_step = (grid_n - 1) as f32 / (h - 1).max(1) as f32;

    for y in 0..h {
        let gy_f = y as f32 * sy_step;
        let gy0 = (gy_f.floor() as usize).min(grid_n - 2);
        let fy = gy_f - gy0 as f32;
        for x in 0..w {
            let gx_f = x as f32 * sx_step;
            let gx0 = (gx_f.floor() as usize).min(grid_n - 2);
            let fx = gx_f - gx0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let i00 = gy0 * grid_n + gx0;
            let i10 = i00 + 1;
            let i01 = i00 + grid_n;
            let i11 = i01 + 1;

            let idx = y * w + x;
            map_x[idx] = coarse_x[i00] * w00
                + coarse_x[i10] * w10
                + coarse_x[i01] * w01
                + coarse_x[i11] * w11;
            map_y[idx] = coarse_y[i00] * w00
                + coarse_y[i10] * w10
                + coarse_y[i01] * w01
                + coarse_y[i11] * w11;
        }
    }
    Some((map_x, map_y))
}

/// Pose-aware multi-landmark TPS + affine fallback hair alignment in `FFHQ_512` space.
/// Returns `(warped_img, warped_hair, warped_head, pose_hair_atten)` where `pose_hair_atten`
/// attenuates smoothly toward `0.0` between `18°..30°` yaw/pitch divergence.
fn align_source_hair_to_target(
    source_ffhq_512: &ImageBgr,
    source_hair_mask_512: &MaskF32,
    source_head_mask_512: Option<&MaskF32>,
    source_kps68_512: Option<&[[f32; 2]]>,
    target_kps68_512: Option<&[[f32; 2]]>,
) -> (ImageBgr, MaskF32, Option<MaskF32>, f32) {
    let (Some(src68), Some(tgt68)) = (
        source_kps68_512.filter(|k| k.len() >= 68),
        target_kps68_512.filter(|k| k.len() >= 68),
    ) else {
        return (
            source_ffhq_512.clone(),
            source_hair_mask_512.clone(),
            source_head_mask_512.cloned(),
            1.0,
        );
    };

    let pose_delta = pose_delta_degrees_68(src68, tgt68);
    let pose_atten = if pose_delta <= 16.0 {
        1.0
    } else {
        (1.0 - (pose_delta - 16.0) / 6.0).clamp(0.0, 1.0)
    };
    if pose_atten <= 0.01 {
        return (
            source_ffhq_512.clone(),
            MaskF32::zeros(source_hair_mask_512.width, source_hair_mask_512.height),
            source_head_mask_512.map(|h| MaskF32::zeros(h.width, h.height)),
            0.0,
        );
    }

    let w = source_ffhq_512.width;
    let h = source_ffhq_512.height;
    let src_anchors = add_crown_anchors(&src68[..68]);
    let tgt_anchors = add_crown_anchors(&tgt68[..68]);

    // Check affine sanity before TPS so wild outlier detections never fold the TPS mesh
    let mut use_affine: Option<Affine2x3> = None;
    if let Some(m_aff) = estimate_affine_2d(&src_anchors, &tgt_anchors) {
        let a = m_aff.m[0][0] as f64;
        let b = m_aff.m[0][1] as f64;
        let c = m_aff.m[1][0] as f64;
        let d = m_aff.m[1][1] as f64;
        let det = a * d - b * c;
        let center_mapped = m_aff.transform_point([256.0, 256.0]);
        let shift = (center_mapped[0] - 256.0).hypot(center_mapped[1] - 256.0);
        let sx = (a * a + c * c).sqrt();
        let sy = (b * b + d * d).sqrt();
        let s_min = sx.min(sy);
        let s_max = sx.max(sy);
        if det > 0.0 && s_min >= 0.72 && s_max <= 1.38 && (s_max / s_min.max(1e-4)) <= 1.35 && shift <= 82.0 {
            use_affine = Some(m_aff);
        }
    }

    // Try TPS warp across the 21 pose+crown anchors (regularized to prevent folding)
    let reg_lambda = 2800.0f64;
    if use_affine.is_some() {
        if let Some((map_x, map_y)) =
            solve_tps_inverse_grid(&tgt_anchors, &src_anchors, w, h, reg_lambda)
        {
            let warped_img = fast_remap_bgr(
                source_ffhq_512,
                &map_x,
                &map_y,
                w,
                h,
                BorderMode::Reflect101,
            );
            let mut warped_hair = fast_remap_mask(
                source_hair_mask_512,
                &map_x,
                &map_y,
                w,
                h,
                BorderMode::Constant(0.0),
            );
            warped_hair.clamp_01();
            let warped_head = source_head_mask_512.map(|hm| {
                let mut wh = fast_remap_mask(
                    hm,
                    &map_x,
                    &map_y,
                    w,
                    h,
                    BorderMode::Constant(0.0),
                );
                wh.clamp_01();
                wh
            });
            return (warped_img, warped_hair, warped_head, pose_atten);
        }
    }

    let m = use_affine
        .or_else(|| weighted_umeyama_2d(&src_anchors, &tgt_anchors, None))
        .unwrap_or_else(Affine2x3::identity);

    let warped_img = fast_warp_affine_bgr(
        source_ffhq_512,
        &m,
        w,
        h,
        BorderMode::Reflect101,
    );
    let mut warped_hair = fast_warp_affine_mask(
        source_hair_mask_512,
        &m,
        w,
        h,
        BorderMode::Constant(0.0),
    );
    warped_hair.clamp_01();
    let warped_head = source_head_mask_512.map(|hm| {
        let mut wh = fast_warp_affine_mask(hm, &m, w, h, BorderMode::Constant(0.0));
        wh.clamp_01();
        wh
    });
    (warped_img, warped_hair, warped_head, pose_atten)
}

/// Fast continuous `f32` `SpatialLab` / `Lab` / `Rct` color transfer using `1/4`-res `fast_gaussian_blur`
/// for the `w/4` low-frequency lighting field (matching `imgproc::apply_color_transfer` numerically).
#[allow(clippy::too_many_arguments)]
fn fast_color_transfer(
    swapped_bgr: &ImageBgr,
    target_bgr: &ImageBgr,
    mask: &MaskF32,
    mode: ColorTransferMode,
    target_mask: Option<&MaskF32>,
    color_state: Option<&mut HashMap<u64, ([f32; 3], [f32; 3])>>,
    track_id: Option<u64>,
    temporal_alpha: f32,
) -> ImageBgr {
    if mode != ColorTransferMode::SpatialLab {
        return apply_color_transfer(
            swapped_bgr,
            target_bgr,
            mask,
            mode,
            target_mask,
            color_state,
            track_id,
            temporal_alpha,
        );
    }
    let w = swapped_bgr.width;
    let h = swapped_bgr.height;
    if w < 128 && h < 128 {
        return apply_color_transfer(
            swapped_bgr,
            target_bgr,
            mask,
            mode,
            target_mask,
            color_state,
            track_id,
            temporal_alpha,
        );
    }

    let target_aligned = if target_bgr.width != w || target_bgr.height != h {
        std::borrow::Cow::Owned(resize_bgr(target_bgr, w, h, Interpolation::Linear))
    } else {
        std::borrow::Cow::Borrowed(target_bgr)
    };
    let mask_aligned = if mask.width != w || mask.height != h {
        std::borrow::Cow::Owned(resize_mask(mask, w, h))
    } else {
        std::borrow::Cow::Borrowed(mask)
    };
    let tgt_mask_owned = target_mask.map(|tm| {
        if tm.width != w || tm.height != h {
            resize_mask(tm, w, h)
        } else {
            tm.clone()
        }
    });
    let use_tgt_mask = tgt_mask_owned
        .as_ref()
        .filter(|tm| tm.data.iter().filter(|&&v| v > 0.25).count() >= 48);

    let mut src_lab = fast_bgr_to_lab_f32(swapped_bgr);
    let dst_lab = fast_bgr_to_lab_f32(&target_aligned);
    let n_px = w * h;

    let masked_stats = |lab: &ImageF32, m: &[f32]| -> Option<([f32; 3], [f32; 3])> {
        let mut cnt = 0usize;
        let mut sum = [0.0f64; 3];
        for (i, &mv) in m.iter().enumerate() {
            if mv > 0.25 {
                let o = i * 3;
                sum[0] += lab.data[o] as f64;
                sum[1] += lab.data[o + 1] as f64;
                sum[2] += lab.data[o + 2] as f64;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return None;
        }
        let inv = 1.0 / cnt as f64;
        let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
        let mut var = [0.0f64; 3];
        for (i, &mv) in m.iter().enumerate() {
            if mv > 0.25 {
                let o = i * 3;
                var[0] += (lab.data[o] as f64 - mean[0]).powi(2);
                var[1] += (lab.data[o + 1] as f64 - mean[1]).powi(2);
                var[2] += (lab.data[o + 2] as f64 - mean[2]).powi(2);
            }
        }
        Some((
            [mean[0] as f32, mean[1] as f32, mean[2] as f32],
            [
                (var[0] * inv).sqrt().max(1e-3) as f32,
                (var[1] * inv).sqrt().max(1e-3) as f32,
                (var[2] * inv).sqrt().max(1e-3) as f32,
            ],
        ))
    };

    let Some((s_mean, s_std)) = masked_stats(&src_lab, &mask_aligned.data) else {
        return swapped_bgr.clone();
    };
    let dst_m = use_tgt_mask
        .map(|m| m.data.as_slice())
        .unwrap_or(&mask_aligned.data);
    let Some((d_mean_raw, d_std_raw)) = masked_stats(&dst_lab, dst_m) else {
        return swapped_bgr.clone();
    };

    let (d_mean, d_std) = if let (Some(state), Some(tid)) = (color_state, track_id) {
        if temporal_alpha > 0.0 {
            if let Some(&(pm, ps)) = state.get(&tid) {
                let l_jump = (d_mean_raw[0] - pm[0]).abs();
                let ab_jump = (d_mean_raw[1] - pm[1]).hypot(d_mean_raw[2] - pm[2]);
                if l_jump > 22.0 || ab_jump > 14.0 {
                    state.insert(tid, (d_mean_raw, d_std_raw));
                    (d_mean_raw, d_std_raw)
                } else {
                    let a = (1.0 - temporal_alpha * 0.65).clamp(0.28, 1.0);
                    let sm_m = [
                        pm[0] + a * (d_mean_raw[0] - pm[0]),
                        pm[1] + a * (d_mean_raw[1] - pm[1]),
                        pm[2] + a * (d_mean_raw[2] - pm[2]),
                    ];
                    let sm_s = [
                        ps[0] + a * (d_std_raw[0] - ps[0]),
                        ps[1] + a * (d_std_raw[1] - ps[1]),
                        ps[2] + a * (d_std_raw[2] - ps[2]),
                    ];
                    state.insert(tid, (sm_m, sm_s));
                    (sm_m, sm_s)
                }
            } else {
                state.insert(tid, (d_mean_raw, d_std_raw));
                (d_mean_raw, d_std_raw)
            }
        } else {
            (d_mean_raw, d_std_raw)
        }
    } else {
        (d_mean_raw, d_std_raw)
    };

    let src_w: Vec<f32> = mask_aligned.data.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    let dst_w: Vec<f32> = if let Some(tm) = use_tgt_mask {
        // Suppress dark beard / deep jaw shadow outliers along the lower jawline so SpatialLab
        // does not paint a dark crescent onto a clean-shaven swapped chin while preserving
        // genuine left/right cheek directional lighting.
        let lower_jaw_y = (h as f32 * 0.58) as usize;
        let dark_thresh = d_mean[0] - 0.85 * d_std[0].max(6.0);
        let mut out_w = Vec::with_capacity(n_px);
        for y in 0..h {
            let in_jaw = y >= lower_jaw_y;
            for x in 0..w {
                let i = y * w + x;
                let mut wv = tm.data[i].clamp(0.0, 1.0);
                if in_jaw && wv > 0.0 {
                    let l_val = dst_lab.data[i * 3];
                    if l_val < dark_thresh {
                        let drop = ((dark_thresh - l_val) / 18.0).clamp(0.0, 1.0);
                        wv *= 1.0 - drop * 0.88;
                    }
                }
                out_w.push(wv);
            }
        }
        out_w
    } else {
        src_w.clone()
    };

    let l_scale = 0.55 + 0.45 * (d_std[0] / s_std[0]).clamp(0.78, 1.28);
    let r_a = (d_std[1] / s_std[1]).clamp(0.72, 1.32);
    let r_b = (d_std[2] / s_std[2]).clamp(0.72, 1.32);

    let mut glob_lab = vec![0.0f32; n_px * 3];
    let mut src_w_lab = vec![0.0f32; n_px * 3];
    let mut dst_w_lab = vec![0.0f32; n_px * 3];
    for i in 0..n_px {
        let o = i * 3;
        let gl = s_mean[0] + (src_lab.data[o] - s_mean[0]) * l_scale;
        let ga = (src_lab.data[o + 1] - s_mean[1]) * r_a + d_mean[1];
        let gb = (src_lab.data[o + 2] - s_mean[2]) * r_b + d_mean[2];
        glob_lab[o] = gl;
        glob_lab[o + 1] = ga;
        glob_lab[o + 2] = gb;

        let sw = src_w[i];
        src_w_lab[o] = gl * sw;
        src_w_lab[o + 1] = ga * sw;
        src_w_lab[o + 2] = gb * sw;

        let dw_i = dst_w[i];
        dst_w_lab[o] = dst_lab.data[o] * dw_i;
        dst_w_lab[o + 1] = dst_lab.data[o + 1] * dw_i;
        dst_w_lab[o + 2] = dst_lab.data[o + 2] * dw_i;
    }

    let dw = (w / 4).max(32);
    let dh = (h / 4).max(32);
    let k = (dw.min(dh) / 4).max(5) | 1;

    let sw_sm = resize_mask(&MaskF32 { width: w, height: h, data: src_w }, dw, dh);
    let dw_sm = resize_mask(&MaskF32 { width: w, height: h, data: dst_w }, dw, dh);
    let sw_b = fast_gaussian_blur_channels(&sw_sm.data, dw, dh, 1, k, 0.0);
    let dw_b = fast_gaussian_blur_channels(&dw_sm.data, dw, dh, 1, k, 0.0);

    let s_w_lab_sm = fast_resize_f32(&ImageF32 { width: w, height: h, channels: 3, data: src_w_lab }, dw, dh);
    let d_w_lab_sm = fast_resize_f32(&ImageF32 { width: w, height: h, channels: 3, data: dst_w_lab }, dw, dh);
    let s_low = fast_gaussian_blur_channels(&s_w_lab_sm.data, dw, dh, 3, k, 0.0);
    let d_low = fast_gaussian_blur_channels(&d_w_lab_sm.data, dw, dh, 3, k, 0.0);

    let mut delta_sm = ImageF32::zeros(dw, dh, 3);
    for i in 0..dw * dh {
        let vf = (sw_b[i].min(dw_b[i]) * 3.0).clamp(0.0, 1.0);
        let swv = sw_b[i].max(1e-4);
        let dwv = dw_b[i].max(1e-4);
        let o = i * 3;
        delta_sm.data[o] = (((d_low[o] / dwv) - (s_low[o] / swv)) * 0.88).clamp(-48.0, 48.0) * vf;
        delta_sm.data[o + 1] =
            (((d_low[o + 1] / dwv) - (s_low[o + 1] / swv)) * 0.35).clamp(-16.0, 16.0) * vf;
        delta_sm.data[o + 2] =
            (((d_low[o + 2] / dwv) - (s_low[o + 2] / swv)) * 0.35).clamp(-16.0, 16.0) * vf;
    }
    let delta_full = fast_resize_f32(&delta_sm, w, h);
    src_lab
        .data
        .par_iter_mut()
        .zip(glob_lab.par_iter())
        .zip(delta_full.data.par_iter())
        .for_each(|((dst, &g), &d)| {
            *dst = (g + d).clamp(0.0, 255.0);
        });

    fast_lab_f32_to_bgr(&src_lab)
}

/// Harmonize source hair exposure, directional lighting, and ambient white-balance in continuous `f32` Lab.
#[allow(clippy::too_many_arguments)]
fn match_hair_lighting(
    source_ffhq: &ImageBgr,
    source_hair_mask: &MaskF32,
    target_ffhq: &ImageBgr,
    target_hair_mask: Option<&MaskF32>,
    target_skin_mask: Option<&MaskF32>,
    color_transfer_mode: ColorTransferMode,
    hair_color_state: &mut HashMap<u64, [f32; 3]>,
    track_id: Option<u64>,
    temporal_alpha: f32,
) -> ImageBgr {
    let src_core_cnt = source_hair_mask.data.iter().filter(|&&v| v > 0.42).count();
    if src_core_cnt < 120 {
        return source_ffhq.clone();
    }

    let mut src_lab = fast_bgr_to_lab_f32(source_ffhq);
    let tgt_lab = fast_bgr_to_lab_f32(target_ffhq);
    let n_px = source_ffhq.width * source_ffhq.height;

    let masked_mean = |lab: &ImageF32, mask: &MaskF32, thresh: f32| -> Option<[f32; 3]> {
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for (i, &m) in mask.data.iter().enumerate() {
            if m > thresh {
                let o = i * 3;
                sum[0] += lab.data[o] as f64;
                sum[1] += lab.data[o + 1] as f64;
                sum[2] += lab.data[o + 2] as f64;
                cnt += 1;
            }
        }
        if cnt < 120 {
            return None;
        }
        let inv = 1.0 / cnt as f64;
        Some([
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ])
    };

    let src_mean = masked_mean(&src_lab, source_hair_mask, 0.42).unwrap_or([128.0, 128.0, 128.0]);
    let tgt_hair_mean = target_hair_mask.and_then(|tm| masked_mean(&tgt_lab, tm, 0.40));
    let tgt_skin_mean = target_skin_mask.and_then(|sm| masked_mean(&tgt_lab, sm, 0.40));

    let mut l_shift = 0.0f32;
    let mut a_shift = 0.0f32;
    let mut b_shift = 0.0f32;

    if let Some(tm) = tgt_hair_mean {
        let raw_l_shift = (tm[0] - src_mean[0]) * 0.45;
        let dark_up_damp = if src_mean[0] < 80.0 && raw_l_shift > 0.0 {
            (src_mean[0] / 80.0).clamp(0.22, 1.0)
        } else {
            1.0
        };
        l_shift = (raw_l_shift * dark_up_damp).clamp(-38.0, 38.0);
        a_shift = ((tm[1] - src_mean[1]) * 0.25).clamp(-11.0, 11.0);
        b_shift = ((tm[2] - src_mean[2]) * 0.25).clamp(-11.0, 11.0);
    } else if let Some(sm) = tgt_skin_mean {
        let raw_l_shift = (sm[0] - 140.0) * 0.25;
        let dark_up_damp = if src_mean[0] < 80.0 && raw_l_shift > 0.0 {
            (src_mean[0] / 80.0).clamp(0.25, 1.0)
        } else {
            1.0
        };
        l_shift = (raw_l_shift * dark_up_damp).clamp(-24.0, 24.0);
    }

    let mut shift_vec = [l_shift, a_shift, b_shift];
    if let Some(tid) = track_id {
        if temporal_alpha > 0.0 {
            if let Some(&prev) = hair_color_state.get(&tid) {
                let max_d = (shift_vec[0] - prev[0])
                    .abs()
                    .max((shift_vec[1] - prev[1]).abs())
                    .max((shift_vec[2] - prev[2]).abs());
                if max_d <= 18.0 {
                    let a = (1.0 - temporal_alpha * 0.65).clamp(0.28, 1.0);
                    shift_vec = [
                        prev[0] + a * (shift_vec[0] - prev[0]),
                        prev[1] + a * (shift_vec[1] - prev[1]),
                        prev[2] + a * (shift_vec[2] - prev[2]),
                    ];
                }
            }
            hair_color_state.insert(tid, shift_vec);
        }
    }

    let l_ref = src_mean[0].max(18.0);
    for px in src_lab.data.chunks_exact_mut(3) {
        let eff_l_shift = if shift_vec[0] > 0.0 && src_mean[0] < 90.0 {
            shift_vec[0] * (px[0] / l_ref).clamp(0.25, 1.30)
        } else {
            shift_vec[0]
        };
        px[0] = (px[0] + eff_l_shift).clamp(0.0, 255.0);
        let da = (px[1] - 128.0) * 1.06 + shift_vec[1];
        let db = (px[2] - 128.0) * 1.06 + shift_vec[2];
        px[1] = (128.0 + da).clamp(0.0, 255.0);
        px[2] = (128.0 + db).clamp(0.0, 255.0);
    }

    if color_transfer_mode == ColorTransferMode::SpatialLab && tgt_hair_mean.is_some() {
        if let Some(th) = target_hair_mask {
            let full_w = source_ffhq.width;
            let full_h = source_ffhq.height;
            let dw = (full_w / 4).max(32);
            let dh = (full_h / 4).max(32);
            let k = (dw.min(dh) / 4).max(7) | 1;

            let sw_full = MaskF32 {
                width: full_w,
                height: full_h,
                data: source_hair_mask
                    .data
                    .iter()
                    .map(|&v| v.clamp(0.0, 1.0))
                    .collect(),
            };
            let tw_full = MaskF32 {
                width: target_ffhq.width,
                height: target_ffhq.height,
                data: th.data.iter().map(|&v| v.clamp(0.0, 1.0)).collect(),
            };

            let mut s_l_w_full = ImageF32::zeros(full_w, full_h, 1);
            let mut t_l_w_full = ImageF32::zeros(full_w, full_h, 1);
            for i in 0..n_px {
                s_l_w_full.data[i] = src_lab.data[i * 3] * sw_full.data[i];
                t_l_w_full.data[i] = tgt_lab.data[i * 3] * tw_full.data[i];
            }

            let sw_sm = resize_mask(&sw_full, dw, dh);
            let tw_sm = resize_mask(&tw_full, dw, dh);
            let sw_b_sm = fast_gaussian_blur_mask(&sw_sm, k, 0.0);
            let tw_b_sm = fast_gaussian_blur_mask(&tw_sm, k, 0.0);
            let s_low_sm = fast_gaussian_blur_channels(&fast_resize_f32(&s_l_w_full, dw, dh).data, dw, dh, 1, k, 0.0);
            let t_low_sm = fast_gaussian_blur_channels(&fast_resize_f32(&t_l_w_full, dw, dh).data, dw, dh, 1, k, 0.0);

            let dark_spatial_damp = if src_mean[0] < 80.0 {
                (src_mean[0] / 80.0).clamp(0.28, 1.0)
            } else {
                1.0
            };
            let mut delta_sm = ImageF32::zeros(dw, dh, 1);
            for i in 0..dw * dh {
                let s_low = s_low_sm[i] / sw_b_sm.data[i].max(1e-4);
                let t_low = t_low_sm[i] / tw_b_sm.data[i].max(1e-4);
                let gate = (sw_b_sm.data[i].min(tw_b_sm.data[i]) * 2.5).clamp(0.0, 1.0);
                let mut d = (t_low - s_low) * 0.35;
                if d > 0.0 {
                    d *= dark_spatial_damp;
                }
                delta_sm.data[i] = d.clamp(-22.0, 22.0) * gate;
            }
            let delta_full = fast_resize_f32(&delta_sm, full_w, full_h);
            for i in 0..n_px {
                let mut d = delta_full.data[i];
                if d > 0.0 && src_mean[0] < 90.0 {
                    d *= (src_lab.data[i * 3] / l_ref).clamp(0.25, 1.30);
                }
                src_lab.data[i * 3] = (src_lab.data[i * 3] + d).clamp(0.0, 255.0);
            }
        }
    }

    fast_lab_f32_to_bgr(&src_lab)
}

fn fast_high_pass_detail_boost(restored: &ImageBgr, pre_restore: &ImageBgr, boost: f32) -> ImageBgr {
    let b = boost.clamp(0.0, 1.0);
    if b <= 0.001 || restored.width == 0 || restored.height == 0 {
        return restored.clone();
    }
    let w = restored.width;
    let h = restored.height;
    let pre_aligned = if pre_restore.width == w && pre_restore.height == h {
        std::borrow::Cow::Borrowed(pre_restore)
    } else {
        std::borrow::Cow::Owned(resize_bgr(pre_restore, w, h, Interpolation::Linear))
    };
    let rst_f = restored.to_f32();
    let pre_f = pre_aligned.to_f32();
    let rst_low = fast_gaussian_blur_channels(&rst_f.data, w, h, 3, 7, 1.3);
    let pre_low = fast_gaussian_blur_channels(&pre_f.data, w, h, 3, 7, 1.4);

    let mut out = vec![0u8; w * h * 3];
    let w_pre = b * 0.32;
    let w_rst = b * 0.24;
    out.par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let off = y * w * 3;
            for i in 0..w * 3 {
                let r = rst_f.data[off + i];
                let hi_r = r - rst_low[off + i];
                let hi_p = pre_f.data[off + i] - pre_low[off + i];
                let val = r + (hi_p * w_pre + hi_r * w_rst).clamp(-22.0, 22.0);
                row[i] = (val + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: w,
        height: h,
        data: out,
    }
}

fn fast_transfer_scene_skin_grain(
    swapped: &ImageBgr,
    target: &ImageBgr,
    skin_mask: Option<&MaskF32>,
    detail_boost: f32,
    restorer_used: bool,
) -> ImageBgr {
    let w = swapped.width;
    let h = swapped.height;
    if w < 16 || h < 16 {
        return swapped.clone();
    }
    let tgt_aligned = if target.width == w && target.height == h {
        std::borrow::Cow::Borrowed(target)
    } else {
        std::borrow::Cow::Owned(resize_bgr(target, w, h, Interpolation::Linear))
    };
    let skin_aligned = skin_mask.map(|sm| {
        if sm.width == w && sm.height == h {
            std::borrow::Cow::Borrowed(sm)
        } else {
            std::borrow::Cow::Owned(resize_mask(sm, w, h))
        }
    });

    let mut swap_lab = fast_bgr_to_lab_f32(swapped);
    let tgt_lab = fast_bgr_to_lab_f32(&tgt_aligned);
    let n_px = w * h;
    let tgt_l: Vec<f32> = (0..n_px).map(|i| tgt_lab.data[i * 3]).collect();
    let tgt_l_low = fast_gaussian_blur_channels(&tgt_l, w, h, 1, 7, 1.2);
    let weight = if restorer_used {
        (0.22 + detail_boost.clamp(0.0, 1.0) * 0.24).clamp(0.10, 0.46)
    } else {
        0.14
    };

    swap_lab
        .data
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(h - 1);
            let y_off = y * w;
            for x in 0..w {
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(w - 1);
                let gx = (tgt_l[y_off + xp1] - tgt_l[y_off + xm1]).abs();
                let gy = (tgt_l[yp1 * w + x] - tgt_l[ym1 * w + x]).abs();
                let edge_gate = (1.0 - (gx + gy) / 36.0).clamp(0.0, 1.0);
                let sk = skin_aligned
                    .as_ref()
                    .map(|m| m.data[y_off + x].clamp(0.0, 1.0))
                    .unwrap_or(1.0);
                let grain = (tgt_l[y_off + x] - tgt_l_low[y_off + x]).clamp(-8.0, 8.0);
                let o = x * 3;
                row[o] = (row[o] + grain * weight * edge_gate * sk).clamp(0.0, 255.0);
            }
        });

    fast_lab_f32_to_bgr(&swap_lab)
}

#[inline]
fn reflect101_idx(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx >= 0 && (idx as usize) < len {
        return idx as usize;
    }
    let period = (2 * (len - 1)) as isize;
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

/// Fast separable 5-tap `[1, 4, 6, 4, 1]/16` Gaussian downsample (`rayon`-parallel).
fn fast_pyr_down_f32(src: &[f32], w: usize, h: usize, ch: usize) -> (Vec<f32>, usize, usize) {
    let dw = (w + 1) / 2;
    let dh = (h + 1) / 2;
    let mut horiz = vec![0.0f32; h * dw * ch];
    horiz
        .par_chunks_mut(dw * ch)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let s_row = &src[y * w * ch..(y + 1) * w * ch];
            for dx in 0..dw {
                let sx = dx * 2;
                let o = dx * ch;
                if sx >= 2 && sx + 2 < w {
                    let b = (sx - 2) * ch;
                    for c in 0..ch {
                        dst_row[o + c] = (s_row[b + c]
                            + 4.0 * s_row[b + ch + c]
                            + 6.0 * s_row[b + 2 * ch + c]
                            + 4.0 * s_row[b + 3 * ch + c]
                            + s_row[b + 4 * ch + c])
                            * (1.0 / 16.0);
                    }
                } else {
                    const W5: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
                    for (k, &kw) in W5.iter().enumerate() {
                        let ix = reflect101_idx(sx as isize + k as isize - 2, w) * ch;
                        for c in 0..ch {
                            dst_row[o + c] += s_row[ix + c] * kw;
                        }
                    }
                }
            }
        });

    let mut out = vec![0.0f32; dw * dh * ch];
    let row_len = dw * ch;
    const W5: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let sy = dy * 2;
            for (k, &kw) in W5.iter().enumerate() {
                let iy = reflect101_idx(sy as isize + k as isize - 2, h);
                let s_row = &horiz[iy * row_len..(iy + 1) * row_len];
                for i in 0..row_len {
                    dst_row[i] += s_row[i] * kw;
                }
            }
        });
    (out, dw, dh)
}

/// Fast separable 5-tap Gaussian upsample (`rayon`-parallel, branchless interior).
fn fast_pyr_up_f32(
    src: &[f32],
    sw: usize,
    sh: usize,
    out_w: usize,
    out_h: usize,
    ch: usize,
) -> Vec<f32> {
    let row_len = out_w * ch;
    let mut horiz = vec![0.0f32; sh * row_len];
    let interior_end = out_w.saturating_sub(2).min((sw.saturating_sub(1)) * 2);
    horiz
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let s_row = &src[y * sw * ch..(y + 1) * sw * ch];
            let safe_start = 2.min(out_w);
            let safe_end = interior_end.max(safe_start);

            for ox in 0..safe_start {
                let o = ox * ch;
                let c0 = ox / 2;
                if ox & 1 == 0 {
                    let xm = reflect101_idx(c0 as isize - 1, sw) * ch;
                    let xc = reflect101_idx(c0 as isize, sw) * ch;
                    let xp = reflect101_idx(c0 as isize + 1, sw) * ch;
                    for c in 0..ch {
                        dst_row[o + c] =
                            (s_row[xm + c] + 6.0 * s_row[xc + c] + s_row[xp + c]) * (1.0 / 8.0);
                    }
                } else {
                    let xl = reflect101_idx(c0 as isize, sw) * ch;
                    let xr = reflect101_idx(c0 as isize + 1, sw) * ch;
                    for c in 0..ch {
                        dst_row[o + c] = (s_row[xl + c] + s_row[xr + c]) * 0.5;
                    }
                }
            }

            if ch == 3 {
                let mut ox = safe_start;
                while ox + 1 < safe_end {
                    let c0 = ox / 2;
                    let xm = (c0 - 1) * 3;
                    let xc = c0 * 3;
                    let xp = (c0 + 1) * 3;
                    let o0 = ox * 3;
                    let o1 = o0 + 3;
                    dst_row[o0] = (s_row[xm] + 6.0 * s_row[xc] + s_row[xp]) * 0.125;
                    dst_row[o0 + 1] = (s_row[xm + 1] + 6.0 * s_row[xc + 1] + s_row[xp + 1]) * 0.125;
                    dst_row[o0 + 2] = (s_row[xm + 2] + 6.0 * s_row[xc + 2] + s_row[xp + 2]) * 0.125;
                    dst_row[o1] = (s_row[xc] + s_row[xp]) * 0.5;
                    dst_row[o1 + 1] = (s_row[xc + 1] + s_row[xp + 1]) * 0.5;
                    dst_row[o1 + 2] = (s_row[xc + 2] + s_row[xp + 2]) * 0.5;
                    ox += 2;
                }
                for ox in ox..out_w {
                    let o = ox * 3;
                    let c0 = ox / 2;
                    if ox & 1 == 0 {
                        let xm = reflect101_idx(c0 as isize - 1, sw) * 3;
                        let xc = reflect101_idx(c0 as isize, sw) * 3;
                        let xp = reflect101_idx(c0 as isize + 1, sw) * 3;
                        for c in 0..3 {
                            dst_row[o + c] =
                                (s_row[xm + c] + 6.0 * s_row[xc + c] + s_row[xp + c]) * 0.125;
                        }
                    } else {
                        let xl = reflect101_idx(c0 as isize, sw) * 3;
                        let xr = reflect101_idx(c0 as isize + 1, sw) * 3;
                        for c in 0..3 {
                            dst_row[o + c] = (s_row[xl + c] + s_row[xr + c]) * 0.5;
                        }
                    }
                }
            } else {
                for ox in safe_start..safe_end {
                    let o = ox * ch;
                    let c0 = ox / 2;
                    if ox & 1 == 0 {
                        let xm = (c0 - 1) * ch;
                        let xc = c0 * ch;
                        let xp = (c0 + 1) * ch;
                        for c in 0..ch {
                            dst_row[o + c] =
                                (s_row[xm + c] + 6.0 * s_row[xc + c] + s_row[xp + c]) * 0.125;
                        }
                    } else {
                        let xl = c0 * ch;
                        let xr = (c0 + 1) * ch;
                        for c in 0..ch {
                            dst_row[o + c] = (s_row[xl + c] + s_row[xr + c]) * 0.5;
                        }
                    }
                }
                for ox in safe_end..out_w {
                    let o = ox * ch;
                    let c0 = ox / 2;
                    if ox & 1 == 0 {
                        let xm = reflect101_idx(c0 as isize - 1, sw) * ch;
                        let xc = reflect101_idx(c0 as isize, sw) * ch;
                        let xp = reflect101_idx(c0 as isize + 1, sw) * ch;
                        for c in 0..ch {
                            dst_row[o + c] =
                                (s_row[xm + c] + 6.0 * s_row[xc + c] + s_row[xp + c]) * 0.125;
                        }
                    } else {
                        let xl = reflect101_idx(c0 as isize, sw) * ch;
                        let xr = reflect101_idx(c0 as isize + 1, sw) * ch;
                        for c in 0..ch {
                            dst_row[o + c] = (s_row[xl + c] + s_row[xr + c]) * 0.5;
                        }
                    }
                }
            }
        });

    let mut out = vec![0.0f32; out_w * out_h * ch];
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(oy, dst_row)| {
            let c0 = oy / 2;
            if oy & 1 == 0 {
                let im = reflect101_idx(c0 as isize - 1, sh) * row_len;
                let ic = reflect101_idx(c0 as isize, sh) * row_len;
                let ip = reflect101_idx(c0 as isize + 1, sh) * row_len;
                let rm = &horiz[im..im + row_len];
                let rc = &horiz[ic..ic + row_len];
                let rp = &horiz[ip..ip + row_len];
                for i in 0..row_len {
                    dst_row[i] = (rm[i] + 6.0 * rc[i] + rp[i]) * 0.125;
                }
            } else {
                let il = reflect101_idx(c0 as isize, sh) * row_len;
                let ir = reflect101_idx(c0 as isize + 1, sh) * row_len;
                let rl = &horiz[il..il + row_len];
                let rr = &horiz[ir..ir + row_len];
                for i in 0..row_len {
                    dst_row[i] = (rl[i] + rr[i]) * 0.5;
                }
            }
        });
    out
}

/// Fast odd-dimension Laplacian pyramid blend (`SPEC.md` §5.3.6).
fn fast_laplacian_pyramid_blend(
    fg: &ImageBgr,
    bg: &ImageBgr,
    alpha: &MaskF32,
    levels: usize,
) -> ImageBgr {
    let w = fg.width;
    let h = fg.height;
    if w < 9 || h < 9 || levels <= 1 {
        let mut out = vec![0u8; w * h * 3];
        out.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let m_off = y * w;
                let p_off = m_off * 3;
                for x in 0..w {
                    let a = alpha.data[m_off + x].clamp(0.0, 1.0);
                    let ia = 1.0 - a;
                    let o = x * 3;
                    for c in 0..3 {
                        let v = fg.data[p_off + o + c] as f32 * a
                            + bg.data[p_off + o + c] as f32 * ia;
                        row[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            });
        return ImageBgr {
            width: w,
            height: h,
            data: out,
        };
    }

    // Pad to odd dimensions `(pw, ph)` to guarantee symmetric pyramid alignment (`SPEC.md` §5.3.6)
    let pw = w | 1;
    let ph = h | 1;
    let mut fg_cur = vec![0.0f32; pw * ph * 3];
    let mut bg_cur = vec![0.0f32; pw * ph * 3];
    let mut a_cur = vec![0.0f32; pw * ph];
    let row3 = pw * 3;
    fg_cur
        .par_chunks_mut(row3)
        .zip(bg_cur.par_chunks_mut(row3))
        .zip(a_cur.par_chunks_mut(pw))
        .enumerate()
        .for_each(|(y, ((f_row, b_row), a_row))| {
            let sy = y.min(h - 1);
            let s_row_m = &alpha.data[sy * w..(sy + 1) * w];
            let s_row_f = &fg.data[sy * w * 3..(sy + 1) * w * 3];
            let s_row_b = &bg.data[sy * w * 3..(sy + 1) * w * 3];
            for x in 0..w {
                a_row[x] = s_row_m[x].clamp(0.0, 1.0);
                let o = x * 3;
                f_row[o] = s_row_f[o] as f32;
                f_row[o + 1] = s_row_f[o + 1] as f32;
                f_row[o + 2] = s_row_f[o + 2] as f32;
                b_row[o] = s_row_b[o] as f32;
                b_row[o + 1] = s_row_b[o + 1] as f32;
                b_row[o + 2] = s_row_b[o + 2] as f32;
            }
            for x in w..pw {
                let sx = w - 1;
                a_row[x] = s_row_m[sx].clamp(0.0, 1.0);
                let so = sx * 3;
                let o = x * 3;
                f_row[o] = s_row_f[so] as f32;
                f_row[o + 1] = s_row_f[so + 1] as f32;
                f_row[o + 2] = s_row_f[so + 2] as f32;
                b_row[o] = s_row_b[so] as f32;
                b_row[o + 1] = s_row_b[so + 1] as f32;
                b_row[o + 2] = s_row_b[so + 2] as f32;
            }
        });

    let eff_levels = levels.clamp(2, 5);
    let mut g_fg = vec![(fg_cur, pw, ph)];
    let mut g_bg = vec![(bg_cur, pw, ph)];
    let mut g_al = vec![(a_cur, pw, ph)];
    for _ in 0..eff_levels {
        let (ref fc, cw, ch) = *g_fg.last().unwrap();
        if cw.min(ch) < 8 {
            break;
        }
        let ref bc = g_bg.last().unwrap().0;
        let ref ac = g_al.last().unwrap().0;
        let ((f_dn, nw, nh), ((b_dn, _, _), (a_dn, _, _))) = rayon::join(
            || fast_pyr_down_f32(fc, cw, ch, 3),
            || {
                rayon::join(
                    || fast_pyr_down_f32(bc, cw, ch, 3),
                    || fast_pyr_down_f32(ac, cw, ch, 1),
                )
            },
        );
        g_fg.push((f_dn, nw, nh));
        g_bg.push((b_dn, nw, nh));
        g_al.push((a_dn, nw, nh));
    }

    let top = g_fg.len() - 1;
    let (ref ft, tw, th) = g_fg[top];
    let (ref bt, _, _) = g_bg[top];
    let (ref at, _, _) = g_al[top];
    let mut recon = vec![0.0f32; tw * th * 3];
    for i in 0..tw * th {
        let a = at[i].clamp(0.0, 1.0);
        let ia = 1.0 - a;
        let o = i * 3;
        recon[o] = ft[o] * a + bt[o] * ia;
        recon[o + 1] = ft[o + 1] * a + bt[o + 1] * ia;
        recon[o + 2] = ft[o + 2] * a + bt[o + 2] * ia;
    }
    let mut rw = tw;
    let mut rh = th;

    for lvl in (0..top).rev() {
        let (ref fc, cw, ch) = g_fg[lvl];
        let (ref bc, _, _) = g_bg[lvl];
        let (ref ac, _, _) = g_al[lvl];

        let (ref f_nxt, nw, nh) = g_fg[lvl + 1];
        let (ref b_nxt, _, _) = g_bg[lvl + 1];
        let (f_up, (b_up, mut cur)) = rayon::join(
            || fast_pyr_up_f32(f_nxt, nw, nh, cw, ch, 3),
            || {
                rayon::join(
                    || fast_pyr_up_f32(b_nxt, nw, nh, cw, ch, 3),
                    || fast_pyr_up_f32(&recon, rw, rh, cw, ch, 3),
                )
            },
        );

        cur.par_chunks_mut(cw * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let m_off = y * cw;
                let p_off = m_off * 3;
                for x in 0..cw {
                    let a = ac[m_off + x].clamp(0.0, 1.0);
                    let ia = 1.0 - a;
                    let o = x * 3;
                    for c in 0..3 {
                        let lap_fg = fc[p_off + o + c] - f_up[p_off + o + c];
                        let lap_bg = bc[p_off + o + c] - b_up[p_off + o + c];
                        row[o + c] += lap_fg * a + lap_bg * ia;
                    }
                }
            });
        recon = cur;
        rw = cw;
        rh = ch;
    }

    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let src_row = &recon[y * pw * 3..y * pw * 3 + w * 3];
            for i in 0..w * 3 {
                row[i] = (src_row[i] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: w,
        height: h,
        data: out,
    }
}

/// Fast ROI inverse affine warp + odd-dimension pyramid / alpha blend onto `frame_bgr`.
fn fast_roi_warp_and_blend(
    frame_bgr: &mut ImageBgr,
    fg_crop: &ImageBgr,
    fg_mask: &MaskF32,
    affine: &Affine2x3,
    blend_mode: BlendMode,
    pyr_levels: usize,
    pad: usize,
) {
    let Some(m_inv) = affine.invert() else {
        return;
    };
    let cw = fg_crop.width as f32;
    let ch = fg_crop.height as f32;
    let corners = [[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]];
    let proj = m_inv.transform_points(&corners);
    let pad_f = pad as f32;
    let x1 = ((proj.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min) - pad_f)
        .floor()
        .max(0.0) as usize)
        .min(frame_bgr.width);
    let y1 = ((proj.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min) - pad_f)
        .floor()
        .max(0.0) as usize)
        .min(frame_bgr.height);
    let x2 = ((proj.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max) + pad_f).ceil()
        as usize)
        .min(frame_bgr.width);
    let y2 = ((proj.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max) + pad_f).ceil()
        as usize)
        .min(frame_bgr.height);
    if x2 <= x1 + 2 || y2 <= y1 + 2 {
        return;
    }

    let roi_w = x2 - x1;
    let roi_h = y2 - y1;
    let mut m_roi = m_inv;
    m_roi.m[0][2] -= x1 as f32;
    m_roi.m[1][2] -= y1 as f32;

    let mut pl = StageLap::new();
    let warped_fg = fast_warp_affine_bgr(fg_crop, &m_roi, roi_w, roi_h, BorderMode::Reflect101);
    let mut warped_mask =
        fast_warp_affine_mask(fg_mask, &m_roi, roi_w, roi_h, BorderMode::Constant(0.0));
    warped_mask.clamp_01();

    pl.lap("warp");
    let bg_roi = frame_bgr.crop_roi(x1, y1, x2, y2);
    let blended = match blend_mode {
        BlendMode::Alpha => {
            let mut out = vec![0u8; roi_w * roi_h * 3];
            out.par_chunks_mut(roi_w * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    let m_off = y * roi_w;
                    let p_off = m_off * 3;
                    for x in 0..roi_w {
                        let a = warped_mask.data[m_off + x];
                        let ia = 1.0 - a;
                        let o = x * 3;
                        for c in 0..3 {
                            let v = warped_fg.data[p_off + o + c] as f32 * a
                                + bg_roi.data[p_off + o + c] as f32 * ia;
                            row[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    }
                });
            ImageBgr {
                width: roi_w,
                height: roi_h,
                data: out,
            }
        }
        _ => {
            fast_laplacian_pyramid_blend(&warped_fg, &bg_roi, &warped_mask, pyr_levels)
        }
    };
    frame_bgr.blit_roi(x1, y1, &blended);
    pl.lap("blend");
    if pl.on {
        eprintln!("  [roi {roi_w}x{roi_h} levels={pyr_levels} {blend_mode:?}]");
    }
    pl.print("warp+blend");
}

/// Interior feature shield WITHOUT any `9x9` eroded moat around the forehead/temples:
/// protects interior eyes, brows, nose, mouth, and inner cheeks while allowing source hair
/// strands to overlap smoothly across a continuous `6-10 px` feathered forehead/temple band.
fn build_continuous_hairline_shield(
    target_face_mask_512: &MaskF32,
    target_kps68_512: Option<&[[f32; 2]]>,
) -> MaskF32 {
    let w = target_face_mask_512.width;
    let h = target_face_mask_512.height;

    // Inset strongly (~17x17) from outer face mask border so forehead/temple perimeter stays
    // open for continuous 6-10 px feathered hairline overlap rather than carving a moat.
    let bin = MaskF32 {
        width: w,
        height: h,
        data: target_face_mask_512
            .data
            .iter()
            .map(|&v| if v > 0.35 { 1.0 } else { 0.0 })
            .collect(),
    };
    let bin_sm = resize_mask(&bin, (w / 2).max(32), (h / 2).max(32));
    let eroded = resize_mask(&fast_morph_rect(&bin_sm, 9, 9, false), w, h);
    let mut shield = fast_gaussian_blur_mask(&eroded, 9, 0.0);

    if let Some(pts) = target_kps68_512.filter(|k| k.len() >= 68) {
        let brow_y = pts[17..27]
            .iter()
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);
        let x_l = ((pts[17][0] + 4.0).round().max(0.0) as usize).min(w);
        let x_r = ((pts[26][0] - 4.0).round() as usize).min(w);
        let y_brow = ((brow_y + 4.0).round().max(0.0) as usize).min(h);
        let y_chin = ((pts[8][1] - 6.0).round() as usize).min(h);
        if x_r > x_l + 8 && y_chin > y_brow + 8 {
            let mut brow_guard = MaskF32::zeros(w, h);
            for y in y_brow..y_chin {
                brow_guard.data[y * w + x_l..y * w + x_r].fill(1.0);
            }
            let bg_blur = fast_gaussian_blur_mask(&brow_guard, 9, 0.0);
            for i in 0..w * h {
                let g = bg_blur.data[i] * target_face_mask_512.data[i].clamp(0.0, 1.0);
                shield.data[i] = shield.data[i].max(g);
            }
        }
    }
    shield.clamp_01();
    shield
}

fn strip_hair_border_outliers(
    source_ffhq: &ImageBgr,
    alpha: &mut MaskF32,
    source_hair_mask: &MaskF32,
) {
    let w = source_ffhq.width;
    let h = source_ffhq.height;
    let mut core_lumas = Vec::new();
    for (i, &m) in source_hair_mask.data.iter().enumerate() {
        if m > 0.72 {
            let o = i * 3;
            let luma = 0.114 * source_ffhq.data[o] as f32
                + 0.587 * source_ffhq.data[o + 1] as f32
                + 0.299 * source_ffhq.data[o + 2] as f32;
            core_lumas.push(luma);
        }
    }
    if core_lumas.len() < 100 {
        return;
    }
    let mid_idx = core_lumas.len() / 2;
    let (_, med_ref, _) = core_lumas.select_nth_unstable_by(mid_idx, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    let med_l = *med_ref;
    if med_l >= 170.0 {
        return;
    }

    let bin = MaskF32 {
        width: w,
        height: h,
        data: source_hair_mask
            .data
            .iter()
            .map(|&v| if v > 0.45 { 1.0 } else { 0.0 })
            .collect(),
    };
    let bin_sm = resize_mask(&bin, (w / 2).max(32), (h / 2).max(32));
    let inner = resize_mask(&fast_morph_rect(&bin_sm, 5, 5, false), w, h);
    for i in 0..w * h {
        if inner.data[i] <= 0.5 {
            let o = i * 3;
            let luma = 0.114 * source_ffhq.data[o] as f32
                + 0.587 * source_ffhq.data[o + 1] as f32
                + 0.299 * source_ffhq.data[o + 2] as f32;
            let outlier = ((luma - (med_l + 32.0)) / 36.0).clamp(0.0, 1.0);
            alpha.data[i] *= 1.0 - outlier * 0.96;
        }
    }
}

/// Multi-scale background-ring color extrapolation over protruding target crown hair
/// (replaces `INPAINT_TELEA` smear and horizontal `chin_y` chop with smooth multi-scale
/// normalized convolution from surrounding clean background ring pixels).
fn erase_protruding_hair_multiscale(
    frame_bgr: &mut ImageBgr,
    erase_mask_512: &MaskF32,
    target_full_head_mask_512: &MaskF32,
    source_head_alpha_512: &MaskF32,
    target_cloth_hat_mask_512: Option<&MaskF32>,
    target_face_mask_512: Option<&MaskF32>,
    target_ffhq_affine: &Affine2x3,
) {
    let w = erase_mask_512.width;
    let h = erase_mask_512.height;

    let src_bin = MaskF32 {
        width: w,
        height: h,
        data: source_head_alpha_512
            .data
            .iter()
            .map(|&v| if v > 0.35 { 1.0 } else { 0.0 })
            .collect(),
    };
    let eroded_src = fast_morph_rect(&src_bin, 5, 5, false);
    let mut protruding = MaskF32::zeros(w, h);
    let mut max_p = 0.0f32;
    for i in 0..w * h {
        let mut p = (erase_mask_512.data[i] - eroded_src.data[i]).clamp(0.0, 1.0);
        if let Some(cm) = target_cloth_hat_mask_512 {
            p *= 1.0 - cm.data[i].clamp(0.0, 1.0);
        }
        if let Some(fm) = target_face_mask_512 {
            p *= 1.0 - fm.data[i].clamp(0.0, 1.0);
        }
        protruding.data[i] = p;
        max_p = max_p.max(p);
    }
    if max_p <= 0.22 {
        return;
    }

    // Build dilated full target head/face exclusion mask so NO target hair, head, or face
    // skin pixels can ever enter the clean background sampling ring `ring_w`.
    let mut head_excl_bin = MaskF32::zeros(w, h);
    for i in 0..w * h {
        let fh = target_full_head_mask_512.data[i];
        let fc = target_face_mask_512.map(|m| m.data[i]).unwrap_or(0.0);
        let er = erase_mask_512.data[i];
        if fh.max(fc).max(er) > 0.15 {
            head_excl_bin.data[i] = 1.0;
        }
    }
    let head_excl_dil = fast_morph_rect(&head_excl_bin, 7, 7, true);

    let Some(m_inv) = target_ffhq_affine.invert() else {
        return;
    };
    let corners = [[0.0, 0.0], [w as f32, 0.0], [w as f32, h as f32], [0.0, h as f32]];
    let proj = m_inv.transform_points(&corners);
    let pad = 24.0f32;
    let x1 = ((proj.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min) - pad)
        .floor()
        .max(0.0) as usize)
        .min(frame_bgr.width);
    let y1 = ((proj.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min) - pad)
        .floor()
        .max(0.0) as usize)
        .min(frame_bgr.height);
    let x2 = ((proj.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max) + pad)
        .ceil() as usize)
        .min(frame_bgr.width);
    let y2 = ((proj.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max) + pad)
        .ceil() as usize)
        .min(frame_bgr.height);
    if x2 < x1 + 8 || y2 < y1 + 8 {
        return;
    }

    let roi_w = x2 - x1;
    let roi_h = y2 - y1;
    let mut m_roi = m_inv;
    m_roi.m[0][2] -= x1 as f32;
    m_roi.m[1][2] -= y1 as f32;

    let w_prot = fast_warp_affine_mask(&protruding, &m_roi, roi_w, roi_h, BorderMode::Constant(0.0));
    let w_src = fast_warp_affine_mask(
        source_head_alpha_512,
        &m_roi,
        roi_w,
        roi_h,
        BorderMode::Constant(0.0),
    );
    let w_full_head = fast_warp_affine_mask(
        &head_excl_dil,
        &m_roi,
        roi_w,
        roi_h,
        BorderMode::Constant(0.0),
    );
    let w_cloth = target_cloth_hat_mask_512
        .map(|cm| fast_warp_affine_mask(cm, &m_roi, roi_w, roi_h, BorderMode::Constant(0.0)))
        .unwrap_or_else(|| MaskF32::zeros(roi_w, roi_h));
    let w_face = target_face_mask_512
        .map(|fm| fast_warp_affine_mask(fm, &m_roi, roi_w, roi_h, BorderMode::Constant(0.0)))
        .unwrap_or_else(|| MaskF32::zeros(roi_w, roi_h));

    let n_roi = roi_w * roi_h;
    let mut erase_mask = MaskF32::zeros(roi_w, roi_h);
    let mut ring_w = ImageF32::zeros(roi_w, roi_h, 1);
    let mut any_erase = false;
    let mut ring_cnt = 0usize;

    for i in 0..n_roi {
        let is_erase =
            w_prot.data[i] > 0.22 && w_src.data[i] < 0.45 && w_cloth.data[i] < 0.35 && w_face.data[i] < 0.30;
        if is_erase {
            erase_mask.data[i] = w_prot.data[i].clamp(0.0, 1.0);
            any_erase = true;
        } else if w_prot.data[i] < 0.10
            && w_src.data[i] < 0.15
            && w_full_head.data[i] < 0.10
            && w_cloth.data[i] < 0.20
            && w_face.data[i] < 0.10
        {
            ring_w.data[i] = 1.0;
            ring_cnt += 1;
        }
    }
    if !any_erase || ring_cnt < 16 {
        return;
    }

    let roi_orig = frame_bgr.crop_roi(x1, y1, x2, y2);
    let roi_f = roi_orig.to_f32();
    let mut ring_c = ImageF32::zeros(roi_w, roi_h, 3);
    for i in 0..n_roi {
        let rw = ring_w.data[i];
        if rw > 0.0 {
            let o = i * 3;
            ring_c.data[o] = roi_f.data[o] * rw;
            ring_c.data[o + 1] = roi_f.data[o + 1] * rw;
            ring_c.data[o + 2] = roi_f.data[o + 2] * rw;
        }
    }

    // Tighter local background-ring Gaussian convolution at 1/4 res so textured backgrounds
    // do not smear into a broad tan halo moat.
    let dw = (roi_w / 4).max(32);
    let dh = (roi_h / 4).max(32);
    let ring_w_sm = fast_resize_f32(&ring_w, dw, dh);
    let ring_c_sm = fast_resize_f32(&ring_c, dw, dh);
    let n_sm = dw * dh;
    let scales = [(3usize, 0.8f32), (7, 2.0), (15, 4.0)];
    let mut accum_c_sm = ImageF32::zeros(dw, dh, 3);
    let mut accum_w_sm = ImageF32::zeros(dw, dh, 1);

    for (ksize, sigma) in scales {
        let wb = fast_gaussian_blur_channels(&ring_w_sm.data, dw, dh, 1, ksize, sigma);
        let cb = fast_gaussian_blur_channels(&ring_c_sm.data, dw, dh, 3, ksize, sigma);
        let scale_priority = 1.0 / sigma;
        for i in 0..n_sm {
            let w_val = wb[i];
            if w_val > 1e-4 {
                let contrib_w = (w_val * 4.0).clamp(0.0, 1.0) * scale_priority;
                let inv_w = 1.0 / w_val;
                let o = i * 3;
                accum_c_sm.data[o] += cb[o] * inv_w * contrib_w;
                accum_c_sm.data[o + 1] += cb[o + 1] * inv_w * contrib_w;
                accum_c_sm.data[o + 2] += cb[o + 2] * inv_w * contrib_w;
                accum_w_sm.data[i] += contrib_w;
            }
        }
    }
    let accum_c = fast_resize_f32(&accum_c_sm, roi_w, roi_h).data;
    let accum_w = fast_resize_f32(&accum_w_sm, roi_w, roi_h).data;

    let feather = fast_gaussian_blur_mask(&erase_mask, 9, 0.0);
    let mut out_roi = roi_orig.clone();
    for i in 0..n_roi {
        let f = (feather.data[i]
            * (1.0 - w_cloth.data[i].clamp(0.0, 1.0))
            * (1.0 - w_face.data[i].clamp(0.0, 1.0)))
        .clamp(0.0, 1.0);
        if f > 0.002 && accum_w[i] > 1e-5 {
            let inv_a = 1.0 / accum_w[i];
            let o = i * 3;
            for c in 0..3 {
                let bg = accum_c[o + c] * inv_a;
                let v = roi_f.data[o + c] * (1.0 - f) + bg * f;
                out_roi.data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    frame_bgr.blit_roi(x1, y1, &out_roi);
}

/// ONNX face swapper (`hyperswap_1a_256` with verified `mask` output & `inswapper_128_fp16` with `emap`),
/// deformation-free structure adaptation, continuous hairline + pose-aware TPS hair warp,
/// foreground border extrapolation, and `track_id: u64` keyed temporal color caches.
#[derive(Debug, Default)]
pub struct FaceSwapper {
    face_color_state: HashMap<u64, ([f32; 3], [f32; 3])>,
    hair_color_state: HashMap<u64, [f32; 3]>,
    mimic_color_state: HashMap<u64, ([f32; 3], [f32; 3])>,
    pub last_hyperswap_mask_stats: Option<(f32, f32, f32)>,
}

impl FaceSwapper {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_temporal(&mut self) {
        self.face_color_state.clear();
        self.hair_color_state.clear();
        self.mimic_color_state.clear();
    }

    pub fn infer_swap_spec(&self, loaded: &LoadedSession) -> (usize, String, String, bool) {
        let img_inp = loaded
            .inputs
            .iter()
            .find(|i| i.shape.len() == 4)
            .or_else(|| loaded.inputs.first())
            .expect("Swapper missing image input");
        let emb_inp = loaded
            .inputs
            .iter()
            .find(|i| i.shape.len() == 2)
            .or_else(|| loaded.inputs.get(1))
            .unwrap_or(img_inp);

        let size = if img_inp.shape.len() == 4 && img_inp.shape[2] > 0 {
            img_inp.shape[2] as usize
        } else {
            128
        };
        let dynamic_batch = img_inp.shape.first().copied().unwrap_or(1) <= 0;
        (size, img_inp.name.clone(), emb_inp.name.clone(), dynamic_batch)
    }

    fn prepare_embedding(&self, loaded: &LoadedSession, source_embedding: &[f32]) -> Result<Vec<f32>> {
        let mut emb = crate::recognizer::l2_normalize(source_embedding);
        if let Some(emap) = loaded.emap_matrix()? {
            if emb.len() == 512 && emap.nrows() == 512 && emap.ncols() == 512 {
                let mut proj = vec![0.0f32; 512];
                for c in 0..512 {
                    let mut acc = 0.0f64;
                    for r in 0..512 {
                        acc += emb[r] as f64 * emap[(r, c)] as f64;
                    }
                    proj[c] = acc as f32;
                }
                emb = crate::recognizer::l2_normalize(&proj);
            }
        }
        Ok(emb)
    }

    fn prepare_input_chw(&self, loaded: &LoadedSession, crop_bgr: &ImageBgr, size: usize) -> Vec<f32> {
        let resized = if crop_bgr.width == size && crop_bgr.height == size {
            std::borrow::Cow::Borrowed(crop_bgr)
        } else {
            std::borrow::Cow::Owned(resize_bgr(crop_bgr, size, size, Interpolation::Linear))
        };
        let swap_rb = loaded
            .model
            .preprocess
            .get("color_space")
            .and_then(|v| v.as_str())
            .map(|s| !s.eq_ignore_ascii_case("bgr"))
            .unwrap_or(true);
        let input_range = loaded
            .model
            .preprocess
            .get("input_range")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let neg1_1 = input_range == "-1_1"
            || (loaded.model.id.to_ascii_lowercase().contains("hyperswap") && input_range != "0_1");
        let (scale, bias) = if neg1_1 {
            (1.0f32 / 127.5, -1.0f32)
        } else {
            (1.0f32 / 255.0, 0.0f32)
        };

        let plane = size * size;
        let mut chw = vec![0.0f32; 3 * plane];
        let (c0, rest) = chw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            let (p0, p1, p2) = if swap_rb {
                (px[2] as f32, px[1] as f32, px[0] as f32)
            } else {
                (px[0] as f32, px[1] as f32, px[2] as f32)
            };
            c0[i] = p0 * scale + bias;
            c1[i] = p1 * scale + bias;
            c2[i] = p2 * scale + bias;
        }
        chw
    }

    fn decode_crop(&self, loaded: &LoadedSession, pred_chw: &[f32], size: usize) -> ImageBgr {
        let plane = size * size;
        let mut p_min = f32::INFINITY;
        for &v in &pred_chw[..(3 * plane).min(pred_chw.len())] {
            if v.is_finite() {
                p_min = p_min.min(v);
            }
        }
        let is_neg1_1 = loaded
            .model
            .preprocess
            .get("input_range")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("-1_1"))
            .unwrap_or(false)
            || p_min < -0.15;
        let swap_rb = loaded
            .model
            .preprocess
            .get("color_space")
            .and_then(|v| v.as_str())
            .map(|s| !s.eq_ignore_ascii_case("bgr"))
            .unwrap_or(true);

        let mut data = vec![0u8; plane * 3];
        if pred_chw.len() < 3 * plane {
            return ImageBgr {
                width: size,
                height: size,
                data,
            };
        }
        let c0 = &pred_chw[0..plane];
        let c1 = &pred_chw[plane..2 * plane];
        let c2 = &pred_chw[2 * plane..3 * plane];

        for i in 0..plane {
            let mut v0 = if c0[i].is_finite() { c0[i] } else { 0.0 };
            let mut v1 = if c1[i].is_finite() { c1[i] } else { 0.0 };
            let mut v2 = if c2[i].is_finite() { c2[i] } else { 0.0 };
            if is_neg1_1 {
                v0 = (v0 + 1.0) * 0.5;
                v1 = (v1 + 1.0) * 0.5;
                v2 = (v2 + 1.0) * 0.5;
            }
            let (b, g, r) = if swap_rb { (v2, v1, v0) } else { (v0, v1, v2) };
            let o = i * 3;
            data[o] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            data[o + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            data[o + 2] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        ImageBgr {
            width: size,
            height: size,
            data,
        }
    }

    /// Run swapper ONNX graph (`hyperswap_1a_256` or `inswapper_128_fp16`), returning
    /// `(swapped_crop, verified_hyperswap_mask)` for every crop.
    pub fn swap_aligned_crops_batch(
        &mut self,
        loaded: &LoadedSession,
        crops_bgr: &[ImageBgr],
        source_embeddings: &[Vec<f32>],
    ) -> Result<Vec<(ImageBgr, Option<MaskF32>)>> {
        if crops_bgr.is_empty() {
            return Ok(Vec::new());
        }
        let (size, img_name, emb_name, dynamic_batch) = self.infer_swap_spec(loaded);
        let img_elem = loaded
            .inputs
            .iter()
            .find(|i| i.name == img_name)
            .map(|i| i.elem_type)
            .unwrap_or(ort::value::TensorElementType::Float32);
        let emb_elem = loaded
            .inputs
            .iter()
            .find(|i| i.name == emb_name)
            .map(|i| i.elem_type)
            .unwrap_or(ort::value::TensorElementType::Float32);

        let batch_n = crops_bgr.len();
        if batch_n > 1 && dynamic_batch {
            let mut img_batch = Vec::with_capacity(batch_n * 3 * size * size);
            let mut emb_batch = Vec::with_capacity(batch_n * 512);
            for (c, e) in crops_bgr.iter().zip(source_embeddings.iter()) {
                img_batch.extend_from_slice(&self.prepare_input_chw(loaded, c, size));
                emb_batch.extend_from_slice(&self.prepare_embedding(loaded, e)?);
            }
            let mut feeds: Vec<(String, SessionInputValue<'static>)> = vec![(
                img_name.clone(),
                make_input_value_f32_or_f16(&[batch_n, 3, size, size], img_batch, img_elem)?,
            )];
            if emb_name != img_name {
                feeds.push((
                    emb_name.clone(),
                    make_input_value_f32_or_f16(&[batch_n, 512], emb_batch, emb_elem)?,
                ));
            }
            let outputs = {
                let mut sess = loaded.session.lock().expect("session lock poisoned");
                run_session_f32(&mut sess, feeds)?
            };
            let (_, pred_all) = &outputs[0];
            let crop_stride = 3 * size * size;
            let mask_out = outputs.get(1);

            let mut results = Vec::with_capacity(batch_n);
            for i in 0..batch_n {
                let crop = self.decode_crop(
                    loaded,
                    &pred_all[i * crop_stride..(i + 1) * crop_stride],
                    size,
                );
                let hs_mask = mask_out.and_then(|(m_shape, m_data)| {
                    let (mh, mw) = match m_shape.as_slice() {
                        [_, _, h, w] => (*h, *w),
                        [_, h, w] => (*h, *w),
                        _ => (size, size),
                    };
                    let m_stride = mh * mw;
                    if m_data.len() >= (i + 1) * m_stride {
                        let verified = verify_hyperswap_mask(
                            &m_data[i * m_stride..(i + 1) * m_stride],
                            mw,
                            mh,
                            size,
                        );
                        if let Some(ref vm) = verified {
                            let min_v = vm.data.iter().copied().fold(f32::INFINITY, f32::min);
                            let max_v = vm.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mean_v = vm.data.iter().sum::<f32>() / vm.data.len().max(1) as f32;
                            self.last_hyperswap_mask_stats = Some((min_v, max_v, mean_v));
                        }
                        verified
                    } else {
                        None
                    }
                });
                results.push((crop, hs_mask));
            }
            return Ok(results);
        }

        let mut results = Vec::with_capacity(batch_n);
        for (c, e) in crops_bgr.iter().zip(source_embeddings.iter()) {
            let chw = self.prepare_input_chw(loaded, c, size);
            let emb = self.prepare_embedding(loaded, e)?;
            let mut feeds: Vec<(String, SessionInputValue<'static>)> = vec![(
                img_name.clone(),
                make_input_value_f32_or_f16(&[1, 3, size, size], chw, img_elem)?,
            )];
            if emb_name != img_name {
                feeds.push((
                    emb_name.clone(),
                    make_input_value_f32_or_f16(&[1, emb.len()], emb, emb_elem)?,
                ));
            }
            let outputs = {
                let mut sess = loaded.session.lock().expect("session lock poisoned");
                run_session_f32(&mut sess, feeds)?
            };
            let crop = self.decode_crop(loaded, &outputs[0].1, size);
            let hs_mask = outputs.get(1).and_then(|(m_shape, m_data)| {
                let (mh, mw) = match m_shape.as_slice() {
                    [1, 1, h, w] => (*h, *w),
                    [1, h, w] => (*h, *w),
                    [h, w] => (*h, *w),
                    _ => (size, size),
                };
                let verified = verify_hyperswap_mask(m_data, mw, mh, size);
                if let Some(ref vm) = verified {
                    let min_v = vm.data.iter().copied().fold(f32::INFINITY, f32::min);
                    let max_v = vm.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mean_v = vm.data.iter().sum::<f32>() / vm.data.len().max(1) as f32;
                    self.last_hyperswap_mask_stats = Some((min_v, max_v, mean_v));
                }
                verified
            });
            results.push((crop, hs_mask));
        }
        Ok(results)
    }

    /// Composite pose-aligned source hair (`FullSwap` on 4GB) using multi-landmark TPS warp,
    /// continuous `6-10 px` feathered forehead/temple overlap (NO eroded moat), and multi-scale
    /// background-ring color extrapolation over protruding target crown hair (NO `INPAINT_TELEA`).
    #[allow(clippy::too_many_arguments)]
    pub fn composite_hair_and_ears(
        &mut self,
        frame_bgr: &mut ImageBgr,
        source_ffhq_512: &ImageBgr,
        source_hair_mask_512: &MaskF32,
        target_ffhq_512: &ImageBgr,
        target_ffhq_affine: &Affine2x3,
        target_cloth_hat_mask_512: Option<&MaskF32>,
        target_cloth_only_mask_512: Option<&MaskF32>,
        target_face_mask_512: Option<&MaskF32>,
        target_hair_mask_512: Option<&MaskF32>,
        source_head_mask_512: Option<&MaskF32>,
        source_kps68_512: Option<&[[f32; 2]]>,
        target_kps68_512: Option<&[[f32; 2]]>,
        target_skin_mask_512: Option<&MaskF32>,
        target_raw_head_mask_512: Option<&MaskF32>,
        target_occlusion_mask_512: Option<&MaskF32>,
        hair_blend_strength: f32,
        color_transfer_mode: ColorTransferMode,
        blend_mode: BlendMode,
        track_id: Option<u64>,
        temporal_alpha: f32,
        erase_protruding_hair: bool,
    ) {
        let strength = hair_blend_strength.clamp(0.0, 1.0);
        let max_src_hair = source_hair_mask_512
            .data
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        if strength <= 0.01 || max_src_hair <= 0.05 {
            return;
        }

        let decontam_src =
            fast_extrapolate_border_colors(source_ffhq_512, source_hair_mask_512, 0.50, 17);
        let (src_img, src_hair, src_head, pose_atten) = align_source_hair_to_target(
            &decontam_src,
            source_hair_mask_512,
            source_head_mask_512,
            source_kps68_512,
            target_kps68_512,
        );
        if pose_atten <= 0.01 {
            return;
        }
        let max_warped_hair = src_hair.data.iter().copied().fold(0.0f32, f32::max);
        if max_warped_hair <= 0.05 {
            return;
        }

        // Hair Compatibility & Seamless Hairline Integration Gate:
        // (b) Source hair boundary clipping (detect hair clipped at x<=6, x>=w-7, y<=6, or y>=h-7)
        let border_clip_score = |m: &MaskF32| -> f32 {
            let mw = m.width;
            let mh = m.height;
            if mw < 16 || mh < 16 {
                return 0.0;
            }
            let mut top_lr = 0usize;
            let mut bot = 0usize;
            for y in 0..mh {
                let is_top = y <= 6;
                let is_bot = y >= mh - 7;
                let row = &m.data[y * mw..(y + 1) * mw];
                for (x, &v) in row.iter().enumerate() {
                    if v > 0.35 {
                        if is_top || x <= 6 || x >= mw - 7 {
                            top_lr += 1;
                        } else if is_bot {
                            bot += 1;
                        }
                    }
                }
            }
            top_lr as f32 + bot as f32 * 0.75
        };
        let eff_clip = border_clip_score(source_hair_mask_512).max(border_clip_score(&src_hair));
        let clip_atten = if eff_clip <= 24.0 {
            1.0
        } else {
            (1.0 - (eff_clip - 24.0) / 72.0).clamp(0.0, 1.0)
        };

        // (c) Target forehead-bangs / curl collision (target hair inside forehead-above-brows zone
        // where source hair is parted/absent -> prevents double-hair collision)
        let mut bang_atten = 1.0f32;
        if let Some(tgt_hair) = target_hair_mask_512 {
            let w = src_hair.width;
            let h = src_hair.height;
            let forehead_box = if let Some(pts) = target_kps68_512.filter(|k| k.len() >= 68) {
                let brow_y = pts[17..27]
                    .iter()
                    .map(|p| p[1])
                    .fold(f32::INFINITY, f32::min);
                let eye_dist = (pts[45][0] - pts[36][0])
                    .hypot(pts[45][1] - pts[36][1])
                    .max(24.0);
                // Focus strictly on the central forehead bangs zone between mid-brows
                // so normal outer hairline curves do not trigger a false collision.
                let xl = (pts[20][0].min(pts[23][0]).round().max(0.0) as usize).min(w);
                let xr = (pts[20][0].max(pts[23][0]).round() as usize).min(w);
                let yt = ((brow_y - eye_dist * 0.30).round().max(0.0) as usize).min(h);
                let yb = ((brow_y + eye_dist * 0.02).round().max(0.0) as usize).min(h);
                Some((xl, xr, yt, yb))
            } else {
                None
            };
            if let Some((xl, xr, yt, yb)) = forehead_box {
                if xr > xl + 8 && yb > yt + 8 {
                    let area = (xr - xl) * (yb - yt);
                    let mut coll = 0usize;
                    for y in yt..yb {
                        let row_off = y * w;
                        for x in xl..xr {
                            if tgt_hair.data[row_off + x] > 0.35
                                && src_hair.data[row_off + x] < 0.35
                            {
                                coll += 1;
                            }
                        }
                    }
                    let coll_ratio = coll as f32 / area.max(1) as f32;
                    if coll_ratio > 0.14 {
                        bang_atten = (1.0 - (coll_ratio - 0.14) / 0.16).clamp(0.0, 1.0);
                    }
                }
            }
        }

        // (d) Large protruding hair mismatch (protruding_area / src_hair_area)
        let mut mismatch_atten = 1.0f32;
        let mut src_cover = MaskF32::zeros(src_hair.width, src_hair.height);
        for i in 0..src_cover.data.len() {
            let sh = src_head_mask_512_val(src_head.as_ref(), i);
            let tf = target_face_mask_512.map(|m| m.data[i]).unwrap_or(0.0);
            src_cover.data[i] = sh.max(src_hair.data[i]).max(tf);
        }
        let chin_y = target_kps68_512
            .filter(|k| k.len() >= 68)
            .map(|k| k[8][1] + 18.0)
            .unwrap_or(380.0)
            .clamp(140.0, 480.0);
        if let Some(tgt_hair) = target_hair_mask_512 {
            let src_hair_area = src_hair.data.iter().filter(|&&v| v > 0.35).count().max(1);
            let mut prot_area = 0usize;
            let chin_lim = (chin_y as usize).min(src_hair.height);
            for y in 0..chin_lim {
                let row_off = y * src_hair.width;
                for x in 0..src_hair.width {
                    let i = row_off + x;
                    if tgt_hair.data[i] > 0.35 && src_cover.data[i] < 0.30 {
                        prot_area += 1;
                    }
                }
            }
            let mismatch_ratio = prot_area as f32 / src_hair_area as f32;
            if mismatch_ratio > 0.35 {
                mismatch_atten = (1.0 - (mismatch_ratio - 0.35) / 0.40).clamp(0.0, 1.0);
            }
        }

        let compat_gate = pose_atten * clip_atten * bang_atten * mismatch_atten;
        let eff_strength = strength * compat_gate;
        if eff_strength <= 0.02 {
            return;
        }

        let mut hair_crop = if color_transfer_mode != ColorTransferMode::None {
            match_hair_lighting(
                &src_img,
                &src_hair,
                target_ffhq_512,
                target_hair_mask_512,
                target_skin_mask_512,
                color_transfer_mode,
                &mut self.hair_color_state,
                track_id,
                temporal_alpha,
            )
        } else {
            src_img
        };

        // Gentle strand crispness
        let hair_f = hair_crop.to_f32();
        let hair_blur = fast_gaussian_blur_channels(&hair_f.data, hair_crop.width, hair_crop.height, 3, 7, 1.0);
        let mut crisp_data = vec![0.0f32; hair_f.data.len()];
        for i in 0..crisp_data.len() {
            crisp_data[i] = hair_f.data[i] * 1.22 - hair_blur[i] * 0.22;
        }
        hair_crop = ImageF32 {
            width: hair_crop.width,
            height: hair_crop.height,
            channels: 3,
            data: crisp_data,
        }
        .to_bgr_u8();

        let eff_opacity = if eff_strength >= 0.80 {
            (eff_strength * 1.06).min(1.0)
        } else {
            eff_strength
        };
        let mut alpha = MaskF32 {
            width: src_hair.width,
            height: src_hair.height,
            data: src_hair
                .data
                .iter()
                .map(|&v| (v.clamp(0.0, 1.0) * eff_opacity).clamp(0.0, 1.0))
                .collect(),
        };
        strip_hair_border_outliers(&hair_crop, &mut alpha, &src_hair);

        if let Some(cloth) = target_cloth_hat_mask_512 {
            for i in 0..alpha.data.len() {
                alpha.data[i] *= 1.0 - cloth.data[i].clamp(0.0, 1.0) * 0.96;
            }
        }
        if let Some(occ) = target_occlusion_mask_512 {
            for i in 0..alpha.data.len() {
                alpha.data[i] *= occ.data[i].clamp(0.0, 1.0);
            }
        }
        if let Some(face_m) = target_face_mask_512 {
            let shield = build_continuous_hairline_shield(face_m, target_kps68_512);
            for i in 0..alpha.data.len() {
                alpha.data[i] *= 1.0 - shield.data[i];
            }
        }

        alpha.zero_border(4);
        alpha.clamp_01();
        if alpha.data.iter().copied().fold(0.0f32, f32::max) <= 0.02 {
            return;
        }

        // Smooth multi-scale background-ring color extrapolation over ALL protruding target hair
        // (no narrow band_dil cutoff; passes FULL target_raw_head_mask_512 for strict ring_w exclusion).
        let hair_cov_ratio =
            src_hair.data.iter().filter(|&&v| v > 0.45).count() as f32 / src_hair.data.len().max(1) as f32;
        if erase_protruding_hair && eff_strength >= 0.55 && hair_cov_ratio >= 0.025 {
            if let Some(tgt_hair) = target_hair_mask_512 {
                let mut prot_hair = MaskF32::zeros(src_hair.width, src_hair.height);

                for y in 0..prot_hair.height {
                    let neck_taper = ((chin_y + 44.0 - y as f32) / 60.0).clamp(0.0, 1.0);
                    for x in 0..prot_hair.width {
                        let i = y * prot_hair.width + x;
                        prot_hair.data[i] =
                            (tgt_hair.data[i] * (1.0 - src_cover.data[i]).clamp(0.0, 1.0) * neck_taper)
                                .clamp(0.0, 1.0);
                    }
                }
                if let Some(face_m) = target_face_mask_512 {
                    let face_bin = MaskF32 {
                        width: face_m.width,
                        height: face_m.height,
                        data: face_m
                            .data
                            .iter()
                            .map(|&v| if v > 0.25 { 1.0 } else { 0.0 })
                            .collect(),
                    };
                    let face_dil = fast_morph_rect(&face_bin, 7, 7, true);
                    for i in 0..prot_hair.data.len() {
                        prot_hair.data[i] *= 1.0 - face_dil.data[i];
                    }
                }
                if let Some(occ) = target_occlusion_mask_512 {
                    for i in 0..prot_hair.data.len() {
                        prot_hair.data[i] *= occ.data[i].clamp(0.0, 1.0);
                    }
                }
                let cloth_gate = target_cloth_only_mask_512.or(target_cloth_hat_mask_512);
                let prot_cnt = prot_hair.data.iter().filter(|&&v| v > 0.35).count();
                if prot_cnt > 80 {
                    let full_head = target_raw_head_mask_512.unwrap_or(tgt_hair);
                    erase_protruding_hair_multiscale(
                        frame_bgr,
                        &prot_hair,
                        full_head,
                        &src_cover,
                        cloth_gate,
                        target_face_mask_512,
                        target_ffhq_affine,
                    );
                }
            }
        }

        // Foreground border extrapolation before inverse affine warp (`SPEC.md` §5.3.6)
        hair_crop = fast_extrapolate_border_colors(&hair_crop, &alpha, 0.40, 17);
        fast_roi_warp_and_blend(
            frame_bgr,
            &hair_crop,
            &alpha,
            target_ffhq_affine,
            blend_mode,
            3,
            12,
        );
    }

    /// Composite full LivePortrait animated `FFHQ_512` head+hair+expression onto target frame.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_portrait_mimic<F>(
        &mut self,
        frame_bgr: &mut ImageBgr,
        generated_512_bgr: &ImageBgr,
        source_head_mask_512: Option<&MaskF32>,
        source_face_mask_512: Option<&MaskF32>,
        source_skin_mask_512: Option<&MaskF32>,
        source_hair_mask_512: Option<&MaskF32>,
        target_ffhq_512: &ImageBgr,
        target_ffhq_affine: &Affine2x3,
        target_skin_mask_512: Option<&MaskF32>,
        target_cloth_hat_mask_512: Option<&MaskF32>,
        target_cloth_only_mask_512: Option<&MaskF32>,
        target_raw_head_mask_512: Option<&MaskF32>,
        params: &SwapParams,
        mut restorer_fn: Option<F>,
        live_fast: bool,
        track_id: Option<u64>,
    ) -> Result<ImageBgr>
    where
        F: FnMut(&ImageBgr, Option<&MaskF32>) -> Result<ImageBgr>,
    {
        let size = generated_512_bgr.width;
        let base = build_elliptical_mask(size, params.mask_feather.max(0.18));
        let chosen = if params.include_hair {
            source_head_mask_512
        } else {
            source_face_mask_512
        };
        let mut mask = match chosen {
            Some(ch) => MaskF32 {
                width: size,
                height: size,
                data: ch
                    .data
                    .iter()
                    .zip(base.data.iter())
                    .map(|(&c, &b)| (c * 0.98 + b * 0.02).clamp(0.0, 1.0))
                    .collect(),
            },
            None => base,
        };

        if params.include_hair {
            if let Some(sh) = source_hair_mask_512 {
                let mut hair_clean = sh.clone();
                strip_hair_border_outliers(generated_512_bgr, &mut hair_clean, sh);
                for i in 0..mask.data.len() {
                    let mut drop_h = (sh.data[i] - hair_clean.data[i]).clamp(0.0, 1.0);
                    if let Some(sf) = source_face_mask_512 {
                        drop_h *= 1.0 - sf.data[i].clamp(0.0, 1.0);
                    }
                    mask.data[i] = (mask.data[i] - drop_h).clamp(0.0, 1.0);
                }
            }
        }

        if let Some(blocker) = target_cloth_only_mask_512.or(target_cloth_hat_mask_512) {
            for i in 0..mask.data.len() {
                mask.data[i] *= 1.0 - blocker.data[i].clamp(0.0, 1.0) * 0.94;
            }
        }

        let mut crop = generated_512_bgr.clone();
        let skin_ref = source_skin_mask_512
            .or(source_face_mask_512)
            .unwrap_or(&mask);
        let ct_mode = if params.color_match {
            params.color_transfer_mode
        } else {
            ColorTransferMode::None
        };

        if ct_mode != ColorTransferMode::None {
            let matched = fast_color_transfer(
                &crop,
                target_ffhq_512,
                skin_ref,
                ct_mode,
                target_skin_mask_512,
                Some(&mut self.mimic_color_state),
                track_id,
                params.face_tracking_smoothing,
            );
            crop = blend_bgr_weighted(&crop, &matched, 0.82);
        }

        if let Some(ref mut restore) = restorer_fn {
            let pre_r = crop.clone();
            crop = restore(&crop, Some(skin_ref))?;
            let eff_boost = params.restorer_detail_boost.max(0.35);
            crop = fast_high_pass_detail_boost(&crop, &pre_r, eff_boost);
            crop = fast_transfer_scene_skin_grain(
                &crop,
                target_ffhq_512,
                Some(skin_ref),
                eff_boost,
                true,
            );
            if ct_mode != ColorTransferMode::None {
                let re_matched = fast_color_transfer(
                    &crop,
                    target_ffhq_512,
                    skin_ref,
                    ct_mode,
                    target_skin_mask_512,
                    Some(&mut self.mimic_color_state),
                    track_id,
                    params.face_tracking_smoothing,
                );
                crop = blend_bgr_weighted(&crop, &re_matched, 0.75);
            }
        } else {
            crop = fast_transfer_scene_skin_grain(
                &crop,
                target_ffhq_512,
                Some(skin_ref),
                params.restorer_detail_boost,
                false,
            );
        }

        // Foreground border extrapolation before inverse affine warp (`SPEC.md` §5.3.6)
        crop = fast_extrapolate_border_colors(&crop, &mask, 0.45, 15);
        mask.zero_border(4);
        mask.clamp_01();

        let strength = params.swap_strength.clamp(0.0, 1.0);
        if strength > 0.001 {
            let scaled_mask = MaskF32 {
                width: mask.width,
                height: mask.height,
                data: mask.data.iter().map(|&v| v * strength).collect(),
            };
            if let Some(raw_head) = target_raw_head_mask_512 {
                erase_protruding_hair_multiscale(
                    frame_bgr,
                    raw_head,
                    raw_head,
                    &scaled_mask,
                    target_cloth_hat_mask_512,
                    None,
                    target_ffhq_affine,
                );
            }
            fast_roi_warp_and_blend(
                frame_bgr,
                &crop,
                &scaled_mask,
                target_ffhq_affine,
                params.blend_mode,
                if live_fast { 3 } else { 4 },
                12,
            );
        }
        Ok(crop)
    }

    /// Composite swapped face in `ArcFace` space with deformation-free structure warp,
    /// single-pass `FFHQ_512` BiSeNet warped via `BorderMode::Constant(0.0)` + soft chin merge,
    /// `ArcFace_256` XSeg, verified `hyperswap` learned `mask` fusion, continuous `f32` Lab color
    /// transfer, GFPGAN FP32 restoration, foreground border extrapolation, and odd-dim pyramid blend.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_swapped_face<F>(
        &mut self,
        frame_bgr: &mut ImageBgr,
        swapped_crop_in: &ImageBgr,
        hyperswap_mask: Option<&MaskF32>,
        aligned_target: &ImageBgr,
        affine_m: &Affine2x3,
        face: &DetectedFace,
        params: &SwapParams,
        masker: Option<&mut FaceMasker>,
        xseg_session: Option<&LoadedSession>,
        bisenet_regions_512: Option<(&BisenetRegions, &Affine2x3)>,
        bisenet_session_fallback: Option<&LoadedSession>,
        mut restorer_fn: Option<F>,
        structure_warp_args: Option<(&[[f32; 2]], &[[f32; 2]], f32)>,
        track_id: Option<u64>,
        temporal_alpha: f32,
        live_fast: bool,
        refresh_xseg: bool,
    ) -> Result<(ImageBgr, Option<MaskF32>)>
    where
        F: FnMut(&ImageBgr, Option<&MaskF32>) -> Result<ImageBgr>,
    {
        let mut swapped_crop = swapped_crop_in.clone();
        let size = swapped_crop.width;
        let mut pl = StageLap::new();

        let diag = crate::profiling::diag_dir_and_tag();
        let dump_bgr = |name: &str, img: &ImageBgr| {
            if let Some((d, diag_tag)) = diag {
                let p = std::path::Path::new(d);
                let _ = std::fs::create_dir_all(p);
                let mut rgb = Vec::with_capacity(img.data.len());
                for px in img.data.chunks_exact(3) {
                    rgb.push(px[2]);
                    rgb.push(px[1]);
                    rgb.push(px[0]);
                }
                let _ = image::save_buffer(
                    p.join(format!("{diag_tag}_{name}.png")),
                    &rgb,
                    img.width as u32,
                    img.height as u32,
                    image::ColorType::Rgb8,
                );
            }
        };
        let dump_mask = |name: &str, m: &MaskF32| {
            if let Some((d, diag_tag)) = diag {
                let p = std::path::Path::new(d);
                let _ = std::fs::create_dir_all(p);
                let gray: Vec<u8> = m.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                let _ = image::save_buffer(
                    p.join(format!("{diag_tag}_{name}.png")),
                    &gray,
                    m.width as u32,
                    m.height as u32,
                    image::ColorType::L8,
                );
            }
        };
        dump_bgr("aligned_target", aligned_target);
        dump_bgr("swapped_raw_pre_struct", &swapped_crop);

        if let Some((tk68_c, sk68_c, s_strength)) = structure_warp_args {
            if let Some((mx, my)) = compute_structure_warp_map(size, size, tk68_c, sk68_c, s_strength) {
                swapped_crop = fast_remap_bgr(&swapped_crop, &mx, &my, size, size, BorderMode::Reflect101);
            }
        }

        let aligned_kps5_vec = affine_m.transform_points(&face.kps5);
        let mut aligned_kps5 = [[0.0f32; 2]; 5];
        aligned_kps5.copy_from_slice(&aligned_kps5_vec[..5]);
        pl.lap("struct");

        let (mut mask_base, skin_base, xseg_arcface) = if let Some(mkr) = masker {
            let bise_ctx = bisenet_regions_512.map(|(reg, m_ffhq)| (reg, m_ffhq, affine_m));
            mkr.build_fused_mask_with_skin(
                aligned_target,
                &aligned_kps5,
                params.mask_mode,
                params.mask_feather,
                params.occlusion_enabled,
                params.eyebrow_preserve,
                params.mouth_preserve,
                xseg_session,
                bise_ctx,
                bisenet_session_fallback,
                hyperswap_mask,
                track_id,
                temporal_alpha,
                live_fast,
                refresh_xseg,
            )?
        } else {
            (build_elliptical_mask(size, params.mask_feather), None, None)
        };
        pl.lap("mask");
        dump_bgr("swapped_raw", &swapped_crop);
        dump_mask("mask_base", &mask_base);

        // Clean up generator boundary artifact before color transfer & GFPGAN:
        // (1) Upper-forehead/temple hallucinated source-hair wisps on bare target forehead skin.
        {
            let eye_dist = (aligned_kps5[1][0] - aligned_kps5[0][0])
                .hypot(aligned_kps5[1][1] - aligned_kps5[0][1])
                .max(16.0);
            let eye_top_y = aligned_kps5[0][1].min(aligned_kps5[1][1]);
            let temple_y_max = ((eye_top_y - eye_dist * 0.34).round().max(0.0) as usize).min(size);

            let luma_px = |img: &ImageBgr, idx: usize| -> f32 {
                let o = idx * 3;
                0.114 * img.data[o] as f32
                    + 0.587 * img.data[o + 1] as f32
                    + 0.299 * img.data[o + 2] as f32
            };

            // (1) Upper forehead/temple smudge cleanup (strictly above eyebrows)
            if temple_y_max > 8 {
                let y_fh_min = temple_y_max / 3;
                let x_c0 = (size as f32 * 0.30) as usize;
                let x_c1 = (size as f32 * 0.70) as usize;
                let mut fh_lumas = Vec::new();
                for y in y_fh_min..temple_y_max {
                    for x in x_c0..x_c1 {
                        let idx = y * size + x;
                        let sk = skin_base.as_ref().map(|s| s.data[idx]).unwrap_or(mask_base.data[idx]);
                        if sk > 0.50 {
                            let ls = luma_px(&swapped_crop, idx);
                            if ls > 65.0 {
                                fh_lumas.push(ls);
                            }
                        }
                    }
                }
                if fh_lumas.len() >= 32 {
                    let mid = fh_lumas.len() / 2;
                    let (_, med_ref, _) = fh_lumas.select_nth_unstable_by(mid, |a, b| {
                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let fh_med = *med_ref;
                    let mut clean_fh = MaskF32::zeros(size, size);
                    let mut bad_fh = MaskF32::zeros(size, size);
                    let mut any_bad = false;
                    let mut temple_keep = MaskF32::filled(size, size, 1.0);
                    for y in 0..temple_y_max {
                        let y_fade = ((temple_y_max - y) as f32 / 8.0).clamp(0.0, 1.0);
                        for x in 0..size {
                            let idx = y * size + x;
                            let m = mask_base.data[idx];
                            let sk = skin_base.as_ref().map(|s| s.data[idx]).unwrap_or(m);
                            if m > 0.05 {
                                let ls = luma_px(&swapped_crop, idx);
                                let lt = luma_px(aligned_target, idx);
                                if lt < fh_med - 24.0 {
                                    let keep = ((lt - (fh_med - 40.0)) / 16.0).clamp(0.0, 1.0);
                                    temple_keep.data[idx] = 1.0 - (1.0 - keep) * y_fade;
                                } else if lt > ls + 10.0 && ls < (lt - 12.0).min(fh_med - 10.0) {
                                    bad_fh.data[idx] =
                                        ((lt - ls - 8.0) / 20.0).clamp(0.0, 1.0);
                                    any_bad = true;
                                } else if sk > 0.45 && ls >= fh_med - 14.0 {
                                    clean_fh.data[idx] = 1.0;
                                }
                            }
                        }
                    }
                    let temple_keep_blur = fast_gaussian_blur_mask(&temple_keep, 5, 0.0);
                    for y in 0..temple_y_max {
                        for x in 0..size {
                            let idx = y * size + x;
                            mask_base.data[idx] *= temple_keep_blur.data[idx].clamp(0.0, 1.0);
                        }
                    }
                    if any_bad {
                        let k_fh = ((size as f32 * 0.14).round() as usize).max(25) | 1;
                        let extrap_fh =
                            fast_extrapolate_border_colors(&swapped_crop, &clean_fh, 0.50, k_fh);
                        let bad_dil = fast_morph_rect(&bad_fh, 5, 5, true);
                        let bad_blur = fast_gaussian_blur_mask(&bad_dil, 9, 0.0);
                        for y in 0..temple_y_max {
                            let y_fade = ((temple_y_max - y) as f32 / 8.0).clamp(0.0, 1.0);
                            for x in 0..size {
                                let idx = y * size + x;
                                let w = (bad_blur.data[idx] * 1.65 * y_fade).clamp(0.0, 1.0);
                                if w > 0.01 {
                                    let o = idx * 3;
                                    for c in 0..3 {
                                        let orig = swapped_crop.data[o + c] as f32;
                                        let ext = extrap_fh.data[o + c] as f32;
                                        swapped_crop.data[o + c] = (orig * (1.0 - w) + ext * w
                                            + 0.5)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        pl.lap("forehead");
        let ct_mode = if params.color_match {
            params.color_transfer_mode
        } else {
            ColorTransferMode::None
        };
        if ct_mode != ColorTransferMode::None {
            swapped_crop = fast_color_transfer(
                &swapped_crop,
                aligned_target,
                &mask_base,
                ct_mode,
                skin_base.as_ref(),
                Some(&mut self.face_color_state),
                track_id,
                temporal_alpha,
            );
        }

        let has_bise = bisenet_regions_512.is_some() || bisenet_session_fallback.is_some();
        if params.mouth_preserve > 0.001
            && !(has_bise && matches!(params.mask_mode, MaskMode::Auto | MaskMode::Fused | MaskMode::Bisenet))
        {
            let mouth_m = build_mouth_preserve_mask(&aligned_kps5, size);
            let mp = params.mouth_preserve.clamp(0.0, 1.0);
            for i in 0..size * size {
                let w = (mouth_m.data[i] * mp).clamp(0.0, 1.0);
                let o = i * 3;
                for c in 0..3 {
                    let v = swapped_crop.data[o + c] as f32 * (1.0 - w)
                        + aligned_target.data[o + c] as f32 * w;
                    swapped_crop.data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }

        pl.lap("color+mouth");
        let mut final_mask = mask_base;
        let mut final_skin = skin_base;
        let mut final_affine = *affine_m;
        let mut final_size = size;

        if let Some(ref mut restore) = restorer_fn {
            let pre_restore = swapped_crop.clone();
            // Compute 512px target/mask context for GFPGAN skin stabilization + post-restore color lock
            let scale_up = 512.0 / size as f32;
            let affine_512 = Affine2x3::from_rows(
                [
                    affine_m.m[0][0] * scale_up,
                    affine_m.m[0][1] * scale_up,
                    affine_m.m[0][2] * scale_up,
                ],
                [
                    affine_m.m[1][0] * scale_up,
                    affine_m.m[1][1] * scale_up,
                    affine_m.m[1][2] * scale_up,
                ],
            );
            let mask_512 = resize_mask(&final_mask, 512, 512);
            let skin_512 = final_skin.as_ref().map(|s| resize_mask(s, 512, 512));

            swapped_crop = restore(&swapped_crop, skin_512.as_ref())?;
            let r_size = swapped_crop.width;
            final_size = r_size;
            let final_target = if r_size == 512 {
                final_affine = affine_512;
                final_mask = mask_512;
                final_skin = skin_512;
                fast_warp_affine_bgr(
                    frame_bgr,
                    &final_affine,
                    512,
                    512,
                    BorderMode::Reflect101,
                )
            } else {
                let s = r_size as f32 / size as f32;
                final_affine = Affine2x3::from_rows(
                    [affine_m.m[0][0] * s, affine_m.m[0][1] * s, affine_m.m[0][2] * s],
                    [affine_m.m[1][0] * s, affine_m.m[1][1] * s, affine_m.m[1][2] * s],
                );
                final_mask = resize_mask(&final_mask, r_size, r_size);
                final_skin = final_skin.map(|sk| resize_mask(&sk, r_size, r_size));
                fast_warp_affine_bgr(
                    frame_bgr,
                    &final_affine,
                    r_size,
                    r_size,
                    BorderMode::Reflect101,
                )
            };

            if params.restorer_detail_boost > 0.001 {
                swapped_crop =
                    fast_high_pass_detail_boost(&swapped_crop, &pre_restore, params.restorer_detail_boost);
                swapped_crop = fast_transfer_scene_skin_grain(
                    &swapped_crop,
                    &final_target,
                    final_skin.as_ref().or(Some(&final_mask)),
                    params.restorer_detail_boost,
                    true,
                );
            }
            if ct_mode != ColorTransferMode::None {
                let matched_hq = fast_color_transfer(
                    &swapped_crop,
                    &final_target,
                    &final_mask,
                    ct_mode,
                    final_skin.as_ref(),
                    Some(&mut self.face_color_state),
                    track_id,
                    temporal_alpha,
                );
                swapped_crop = blend_bgr_weighted(&swapped_crop, &matched_hq, 0.80);
            }
            dump_bgr("after_restore", &swapped_crop);
        } else {
            swapped_crop = fast_transfer_scene_skin_grain(
                &swapped_crop,
                aligned_target,
                final_skin.as_ref().or(Some(&final_mask)),
                params.restorer_detail_boost,
                false,
            );
        }

        pl.lap("restore/grain");
        let strength = params.swap_strength.clamp(0.0, 1.0);
        if strength <= 0.001 {
            return Ok((swapped_crop, xseg_arcface));
        }

        // Foreground border color extrapolation BEFORE inverse affine warp on ALL modes (`SPEC.md` §5.3.6).
        // Two-stage wide extrapolation clears dark beard/shadow pixels well past the outer feather
        // and 4-level Laplacian pyramid skirt.
        let k_stage1 = ((final_size as f32 * 0.05).round() as usize).max(13) | 1;
        let k_stage2 = ((final_size as f32 * 0.09).round() as usize).max(19) | 1;
        swapped_crop = fast_extrapolate_border_colors(&swapped_crop, &final_mask, 0.58, k_stage1);
        swapped_crop = fast_extrapolate_border_colors(&swapped_crop, &final_mask, 0.42, k_stage2);
        pl.lap("extrapolate");
        dump_bgr("after_restore_extrap", &swapped_crop);
        dump_mask("final_mask", &final_mask);
        let scaled_mask = if (strength - 1.0).abs() > 1e-4 {
            MaskF32 {
                width: final_mask.width,
                height: final_mask.height,
                data: final_mask.data.iter().map(|&v| v * strength).collect(),
            }
        } else {
            final_mask
        };

        fast_roi_warp_and_blend(
            frame_bgr,
            &swapped_crop,
            &scaled_mask,
            &final_affine,
            params.blend_mode,
            if live_fast || final_size < 384 { 3 } else { 4 },
            16,
        );
        pl.lap("warp+blend");
        pl.print("composite");
        Ok((swapped_crop, xseg_arcface))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swap_face_in_frame<F>(
        &mut self,
        loaded: &LoadedSession,
        frame_bgr: &mut ImageBgr,
        face: &DetectedFace,
        source_embedding: &[f32],
        params: &SwapParams,
        restorer_fn: Option<F>,
        masker: Option<&mut FaceMasker>,
        xseg_session: Option<&LoadedSession>,
        bisenet_regions_512: Option<(&BisenetRegions, &Affine2x3)>,
        bisenet_session_fallback: Option<&LoadedSession>,
        track_id: Option<u64>,
    ) -> Result<(ImageBgr, Affine2x3)>
    where
        F: FnMut(&ImageBgr, Option<&MaskF32>) -> Result<ImageBgr>,
    {
        let (size, _, _, _) = self.infer_swap_spec(loaded);
        let (aligned_target, affine_m) =
            align_face(frame_bgr, &face.kps5, size, AlignTemplate::Arcface, face.kps_scores);
        let mut results = self.swap_aligned_crops_batch(
            loaded,
            &[aligned_target.clone()],
            &[source_embedding.to_vec()],
        )?;
        let (swapped_crop, hs_mask) = results.remove(0);
        let (final_crop, _) = self.composite_swapped_face(
            frame_bgr,
            &swapped_crop,
            hs_mask.as_ref(),
            &aligned_target,
            &affine_m,
            face,
            params,
            masker,
            xseg_session,
            bisenet_regions_512,
            bisenet_session_fallback,
            restorer_fn,
            None,
            track_id,
            params.face_tracking_smoothing,
            false,
            true,
        )?;
        Ok((final_crop, affine_m))
    }
}

fn src_head_mask_512_val(opt: Option<&MaskF32>, i: usize) -> f32 {
    opt.map(|m| m.data[i]).unwrap_or(0.0)
}

fn blend_bgr_weighted(a: &ImageBgr, b: &ImageBgr, w_b: f32) -> ImageBgr {
    let wb = w_b.clamp(0.0, 1.0);
    let wa = 1.0 - wb;
    let mut data = vec![0u8; a.data.len()];
    for i in 0..a.data.len() {
        let v = a.data[i] as f32 * wa + b.data[i] as f32 * wb;
        data[i] = (v + 0.5).clamp(0.0, 255.0) as u8;
    }
    ImageBgr {
        width: a.width,
        height: a.height,
        data,
    }
}
