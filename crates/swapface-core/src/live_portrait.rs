use ort::session::SessionInputValue;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32};
use crate::error::{Result, SwapError};
use crate::imgproc::{resize_bgr, ImageBgr, Interpolation};
use crate::vram::LoadedSession;

pub const POSE_LOCKED_KP_INDICES: &[usize] = &[0, 4, 5, 8, 9];
pub const EXPRESSION_MIN: f32 = -0.35;
pub const EXPRESSION_MAX: f32 = 0.35;
pub const ANGLE_MAX_DEG: f32 = 35.0;

pub fn limit_expression(exp: &[[f32; 3]]) -> Vec<[f32; 3]> {
    exp.iter()
        .map(|&[x, y, z]| {
            [
                x.clamp(EXPRESSION_MIN, EXPRESSION_MAX),
                y.clamp(EXPRESSION_MIN, EXPRESSION_MAX),
                z.clamp(-0.20, 0.20),
            ]
        })
        .collect()
}

pub fn limit_angle(pitch_deg: f32, yaw_deg: f32, roll_deg: f32, max_deg: f32) -> (f32, f32, f32) {
    (
        pitch_deg.clamp(-max_deg, max_deg),
        yaw_deg.clamp(-max_deg, max_deg),
        roll_deg.clamp(-max_deg, max_deg),
    )
}

/// Build 3x3 extrinsic 'xyz' rotation matrix `Rz(roll) * Ry(yaw) * Rx(pitch)`.
pub fn create_rotation(pitch_deg: f32, yaw_deg: f32, roll_deg: f32) -> [[f32; 3]; 3] {
    let rx = pitch_deg.to_radians();
    let ry = yaw_deg.to_radians();
    let rz = roll_deg.to_radians();

    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    let r_x = [[1.0f32, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let r_y = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let r_z = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];

    let zy = matmul_3x3(&r_z, &r_y);
    matmul_3x3(&zy, &r_x)
}

#[inline]
fn matmul_3x3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

pub fn rotation_to_euler_xyz(r: &[[f32; 3]; 3]) -> (f32, f32, f32) {
    let sy = (-r[2][0] as f64).clamp(-1.0, 1.0);
    let pitch = if sy.abs() < 0.9999 {
        (r[2][1] as f64).atan2(r[2][2] as f64).to_degrees()
    } else {
        0.0
    };
    let yaw = sy.asin().to_degrees();
    let roll = if sy.abs() < 0.9999 {
        (r[1][0] as f64).atan2(r[0][0] as f64).to_degrees()
    } else {
        (-(r[0][1] as f64)).atan2(r[1][1] as f64).to_degrees()
    };
    (pitch as f32, yaw as f32, roll as f32)
}

pub fn blend_rotation_delta(rot_rel: &[[f32; 3]; 3], alpha: f32) -> [[f32; 3]; 3] {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.001 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (p, y, r) = rotation_to_euler_xyz(rot_rel);
    let (p, y, r) = limit_angle(p * a, y * a, r * a, ANGLE_MAX_DEG);
    create_rotation(p, y, r)
}

pub fn compute_eye_ratios_68(kps68: Option<&[[f32; 2]]>) -> (f32, f32) {
    let Some(pts) = kps68.filter(|k| k.len() >= 48) else {
        return (0.28, 0.28);
    };
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let l_w = dist(pts[39], pts[36]).max(1.0);
    let l_h = 0.5 * (dist(pts[37], pts[41]) + dist(pts[38], pts[40]));
    let r_w = dist(pts[45], pts[42]).max(1.0);
    let r_h = 0.5 * (dist(pts[43], pts[47]) + dist(pts[44], pts[46]));
    (
        (l_h / l_w).clamp(0.02, 0.75),
        (r_h / r_w).clamp(0.02, 0.75),
    )
}

pub fn compute_lip_ratio_68(kps68: Option<&[[f32; 2]]>) -> f32 {
    let Some(pts) = kps68.filter(|k| k.len() >= 68) else {
        return 0.06;
    };
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let m_w = dist(pts[54], pts[48]).max(1.0);
    let m_h = 0.5 * (dist(pts[62], pts[66]) + dist(pts[63], pts[65]));
    (m_h / m_w).clamp(0.0, 0.85)
}

/// Extracted LivePortrait 3D pose, scale, translation, expression delta, and 21 implicit keypoints.
#[derive(Clone, Debug)]
pub struct MotionResult {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub scale: f32,
    pub translation: [f32; 3],
    pub exp: Vec<[f32; 3]>,
    pub kp: Vec<[f32; 3]>,
    pub rotation: [[f32; 3]; 3],
    pub canonical_kp: Vec<[f32; 3]>,
}

impl MotionResult {
    pub fn compute_canonical_kp(
        kp: &[[f32; 3]],
        rot: &[[f32; 3]; 3],
        exp: &[[f32; 3]],
        scale: f32,
        translation: [f32; 3],
    ) -> Vec<[f32; 3]> {
        kp.iter()
            .zip(exp.iter())
            .map(|(k, e)| {
                // k @ R.T
                let kx = k[0] * rot[0][0] + k[1] * rot[0][1] + k[2] * rot[0][2];
                let ky = k[0] * rot[1][0] + k[1] * rot[1][1] + k[2] * rot[1][2];
                let kz = k[0] * rot[2][0] + k[1] * rot[2][1] + k[2] * rot[2][2];
                [
                    scale * (kx + e[0]) + translation[0],
                    scale * (ky + e[1]) + translation[1],
                    scale * (kz + e[2]) + translation[2],
                ]
            })
            .collect()
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(7 + 21 * 6);
        out.push(self.pitch);
        out.push(self.yaw);
        out.push(self.roll);
        out.push(self.scale);
        out.extend_from_slice(&self.translation);
        for p in self.exp.iter().take(21) {
            out.extend_from_slice(p);
        }
        for p in self.kp.iter().take(21) {
            out.extend_from_slice(p);
        }
        out
    }

    pub fn from_slice(data: &[f32]) -> Option<Self> {
        if data.len() < 7 + 21 * 6 {
            return None;
        }
        let pitch = data[0];
        let yaw = data[1];
        let roll = data[2];
        let scale = data[3];
        let translation = [data[4], data[5], data[6]];
        let mut exp = Vec::with_capacity(21);
        for i in 0..21 {
            let o = 7 + i * 3;
            exp.push([data[o], data[o + 1], data[o + 2]]);
        }
        let mut kp = Vec::with_capacity(21);
        for i in 0..21 {
            let o = 7 + 63 + i * 3;
            kp.push([data[o], data[o + 1], data[o + 2]]);
        }
        let rotation = create_rotation(pitch, yaw, roll);
        let canonical_kp = Self::compute_canonical_kp(&kp, &rotation, &exp, scale, translation);
        Some(Self {
            pitch,
            yaw,
            roll,
            scale,
            translation,
            exp,
            kp,
            rotation,
            canonical_kp,
        })
    }
}

fn flatten_kp21(pts: &[[f32; 3]]) -> Vec<f32> {
    let mut flat = Vec::with_capacity(63);
    for p in pts.iter().take(21) {
        flat.push(p[0]);
        flat.push(p[1]);
        flat.push(p[2]);
    }
    while flat.len() < 63 {
        flat.push(0.0);
    }
    flat
}

fn unflatten_kp21(data: &[f32]) -> Vec<[f32; 3]> {
    let mut pts = Vec::with_capacity(21);
    for chunk in data.chunks_exact(3).take(21) {
        pts.push([chunk[0], chunk[1], chunk[2]]);
    }
    while pts.len() < 21 {
        pts.push([0.0, 0.0, 0.0]);
    }
    pts
}

/// Executes LivePortrait 3D feature extraction, 0-D scalar motion parsing, eye/lip retargeting,
/// stitching, and 512x512 SPADE synthesis.
#[derive(Debug, Default)]
pub struct LivePortraitEngine;

impl LivePortraitEngine {
    pub fn new() -> Self {
        Self
    }

    fn prep_256_rgb_nchw(crop_512_bgr: &ImageBgr) -> Vec<f32> {
        let resized = if crop_512_bgr.width == 256 && crop_512_bgr.height == 256 {
            std::borrow::Cow::Borrowed(crop_512_bgr)
        } else {
            std::borrow::Cow::Owned(resize_bgr(crop_512_bgr, 256, 256, Interpolation::Linear))
        };
        let plane = 256 * 256;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let inv_255 = 1.0f32 / 255.0;
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            c0[i] = px[2] as f32 * inv_255;
            c1[i] = px[1] as f32 * inv_255;
            c2[i] = px[0] as f32 * inv_255;
        }
        nchw
    }

    fn decode_512_bgr(shape: &[usize], pred: &[f32]) -> ImageBgr {
        let (h, w) = match shape {
            [1, 3, hh, ww] => (*hh, *ww),
            [3, hh, ww] => (*hh, *ww),
            _ => (512, 512),
        };
        let plane = h * w;
        let mut data = vec![0u8; plane * 3];
        if pred.len() < 3 * plane {
            return ImageBgr {
                width: w,
                height: h,
                data,
            };
        }
        let ch_r = &pred[0..plane];
        let ch_g = &pred[plane..2 * plane];
        let ch_b = &pred[2 * plane..3 * plane];
        for i in 0..plane {
            let r = if ch_r[i].is_finite() { ch_r[i] } else { 0.0 };
            let g = if ch_g[i].is_finite() { ch_g[i] } else { 0.0 };
            let b = if ch_b[i].is_finite() { ch_b[i] } else { 0.0 };
            let o = i * 3;
            data[o] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            data[o + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            data[o + 2] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        ImageBgr {
            width: w,
            height: h,
            data,
        }
    }

    /// Extract 3D volumetric appearance features `[1, 32, 16, 64, 64]` for a source crop.
    pub fn extract_feature_volume(
        &self,
        feat_sess: &LoadedSession,
        crop_512_bgr: &ImageBgr,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let inp_meta = feat_sess
            .primary_input()
            .ok_or_else(|| SwapError::Inference("LivePortrait feature extractor missing input".into()))?;
        let nchw = Self::prep_256_rgb_nchw(crop_512_bgr);
        let inp_val = make_input_value_f32_or_f16(&[1, 3, 256, 256], nchw, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = feat_sess.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };
        Ok(outputs.into_iter().next().unwrap())
    }

    /// Extract 3D pose (0-D scalar `pitch/yaw/roll` `shape == []`), scale, translation,
    /// expression delta, and 21 implicit keypoints.
    pub fn extract_motion(
        &self,
        mot_sess: &LoadedSession,
        crop_512_bgr: &ImageBgr,
    ) -> Result<MotionResult> {
        let inp_meta = mot_sess
            .primary_input()
            .ok_or_else(|| SwapError::Inference("LivePortrait motion extractor missing input".into()))?;
        let nchw = Self::prep_256_rgb_nchw(crop_512_bgr);
        let inp_val = make_input_value_f32_or_f16(&[1, 3, 256, 256], nchw, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = mot_sess.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };
        if outputs.len() < 7 {
            return Err(SwapError::Inference(format!(
                "LivePortrait motion extractor returned {} outputs, expected 7",
                outputs.len()
            )));
        }

        let find_out = |name: &str, fallback_idx: usize| -> &[f32] {
            if let Some(pos) = mot_sess.outputs.iter().position(|o| o.name == name) {
                if pos < outputs.len() {
                    return &outputs[pos].1;
                }
            }
            &outputs[fallback_idx].1
        };

        let pitch = find_out("pitch", 0).first().copied().unwrap_or(0.0);
        let yaw = find_out("yaw", 1).first().copied().unwrap_or(0.0);
        let roll = find_out("roll", 2).first().copied().unwrap_or(0.0);
        let scale = find_out("scale", 3).first().copied().unwrap_or(1.0);
        let t_sl = find_out("translation", 4);
        let translation = [
            t_sl.first().copied().unwrap_or(0.0),
            t_sl.get(1).copied().unwrap_or(0.0),
            t_sl.get(2).copied().unwrap_or(0.0),
        ];
        let exp = unflatten_kp21(find_out("expression", 5));
        let kp = unflatten_kp21(find_out("motion_points", 6));

        let rotation = create_rotation(pitch, yaw, roll);
        let canonical_kp = MotionResult::compute_canonical_kp(&kp, &rotation, &exp, scale, translation);
        Ok(MotionResult {
            pitch,
            yaw,
            roll,
            scale,
            translation,
            exp,
            kp,
            rotation,
            canonical_kp,
        })
    }

    pub fn run_stitcher(
        &self,
        stitcher_sess: Option<&LoadedSession>,
        target_kp: &[[f32; 3]],
        source_kp: &[[f32; 3]],
        strip_global_xy: bool,
    ) -> Result<Vec<[f32; 3]>> {
        let Some(sess_meta) = stitcher_sess else {
            return Ok(source_kp.to_vec());
        };
        if sess_meta.inputs.len() < 2 {
            return Ok(source_kp.to_vec());
        }
        let tgt_inp = sess_meta
            .inputs
            .iter()
            .find(|i| i.name == "target")
            .unwrap_or(&sess_meta.inputs[0]);
        let src_inp = sess_meta
            .inputs
            .iter()
            .find(|i| i.name == "source")
            .unwrap_or(&sess_meta.inputs[1]);

        let feeds = vec![
            (
                tgt_inp.name.clone(),
                make_input_value_f32_or_f16(&[1, 21, 3], flatten_kp21(target_kp), tgt_inp.elem_type)?,
            ),
            (
                src_inp.name.clone(),
                make_input_value_f32_or_f16(&[1, 21, 3], flatten_kp21(source_kp), src_inp.elem_type)?,
            ),
        ];
        let outputs = {
            let mut sess = sess_meta.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, feeds)?
        };
        let arr = unflatten_kp21(&outputs[0].1);
        if arr
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Ok(source_kp.to_vec());
        }
        if strip_global_xy {
            let mut dx = [0.0f32; 21];
            let mut dy = [0.0f32; 21];
            let mut dz = [0.0f32; 21];
            for i in 0..21 {
                dx[i] = arr[i][0] - source_kp[i][0];
                dy[i] = arr[i][1] - source_kp[i][1];
                dz[i] = arr[i][2] - source_kp[i][2];
            }
            let mean_dx = dx.iter().sum::<f32>() / 21.0;
            let mean_dy = dy.iter().sum::<f32>() / 21.0;
            let out = (0..21)
                .map(|i| {
                    [
                        source_kp[i][0] + (dx[i] - mean_dx).clamp(-0.06, 0.06),
                        source_kp[i][1] + (dy[i] - mean_dy).clamp(-0.06, 0.06),
                        source_kp[i][2] + dz[i].clamp(-0.06, 0.06),
                    ]
                })
                .collect();
            return Ok(out);
        }
        Ok(arr)
    }

    fn apply_eye_retarget(
        &self,
        eye_sess: Option<&LoadedSession>,
        kp_ref: &[[f32; 3]],
        src_eye_ratios: (f32, f32),
        tgt_eye_ratio: f32,
        strength: f32,
    ) -> Vec<[f32; 3]> {
        let Some(sess_meta) = eye_sess else {
            return vec![[0.0; 3]; 21];
        };
        if strength <= 0.001 {
            return vec![[0.0; 3]; 21];
        }
        let Some(inp) = sess_meta.primary_input() else {
            return vec![[0.0; 3]; 21];
        };
        let mut vec = flatten_kp21(kp_ref);
        vec.push(src_eye_ratios.0);
        vec.push(src_eye_ratios.1);
        vec.push(tgt_eye_ratio);
        let Ok(inp_val) = make_input_value_f32_or_f16(&[1, 66], vec, inp.elem_type) else {
            return vec![[0.0; 3]; 21];
        };
        let Ok(outputs) = ({
            let mut sess = sess_meta.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp.name.clone(), inp_val)])
        }) else {
            return vec![[0.0; 3]; 21];
        };
        let delta = unflatten_kp21(&outputs[0].1);
        if delta
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return vec![[0.0; 3]; 21];
        }
        let s = strength.clamp(0.0, 1.0);
        delta
            .into_iter()
            .map(|p| {
                [
                    (p[0] * s).clamp(-0.15, 0.15),
                    (p[1] * s).clamp(-0.15, 0.15),
                    (p[2] * s).clamp(-0.15, 0.15),
                ]
            })
            .collect()
    }

    fn apply_lip_retarget(
        &self,
        lip_sess: Option<&LoadedSession>,
        kp_ref: &[[f32; 3]],
        src_lip_ratio: f32,
        tgt_lip_ratio: f32,
        strength: f32,
    ) -> Vec<[f32; 3]> {
        let Some(sess_meta) = lip_sess else {
            return vec![[0.0; 3]; 21];
        };
        if strength <= 0.001 {
            return vec![[0.0; 3]; 21];
        }
        let Some(inp) = sess_meta.primary_input() else {
            return vec![[0.0; 3]; 21];
        };
        let mut vec = flatten_kp21(kp_ref);
        vec.push(src_lip_ratio);
        vec.push(tgt_lip_ratio);
        let Ok(inp_val) = make_input_value_f32_or_f16(&[1, 65], vec, inp.elem_type) else {
            return vec![[0.0; 3]; 21];
        };
        let Ok(outputs) = ({
            let mut sess = sess_meta.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp.name.clone(), inp_val)])
        }) else {
            return vec![[0.0; 3]; 21];
        };
        let delta = unflatten_kp21(&outputs[0].1);
        if delta
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return vec![[0.0; 3]; 21];
        }
        let s = strength.clamp(0.0, 1.0);
        delta
            .into_iter()
            .map(|p| {
                [
                    (p[0] * s).clamp(-0.18, 0.18),
                    (p[1] * s).clamp(-0.18, 0.18),
                    (p[2] * s).clamp(-0.18, 0.18),
                ]
            })
            .collect()
    }

    /// Synthesize animated `512x512` BGR portrait crop from `feature_volume` and motion points.
    pub fn generate_portrait(
        &self,
        gen_sess: &LoadedSession,
        feature_volume_shape: &[usize],
        feature_volume: &[f32],
        source_kp: &[[f32; 3]],
        target_kp: &[[f32; 3]],
    ) -> Result<ImageBgr> {
        let fv_inp = gen_sess
            .inputs
            .iter()
            .find(|i| i.name == "feature_volume" || i.shape.len() == 5)
            .ok_or_else(|| SwapError::Inference("Generator missing feature_volume input".into()))?;
        let src_inp = gen_sess
            .inputs
            .iter()
            .find(|i| i.name == "source")
            .or_else(|| gen_sess.inputs.get(1))
            .ok_or_else(|| SwapError::Inference("Generator missing source input".into()))?;
        let tgt_inp = gen_sess
            .inputs
            .iter()
            .find(|i| i.name == "target")
            .or_else(|| gen_sess.inputs.get(2))
            .ok_or_else(|| SwapError::Inference("Generator missing target input".into()))?;

        let feeds: Vec<(String, SessionInputValue<'static>)> = vec![
            (
                fv_inp.name.clone(),
                make_input_value_f32_or_f16(
                    feature_volume_shape,
                    feature_volume.to_vec(),
                    fv_inp.elem_type,
                )?,
            ),
            (
                src_inp.name.clone(),
                make_input_value_f32_or_f16(&[1, 21, 3], flatten_kp21(source_kp), src_inp.elem_type)?,
            ),
            (
                tgt_inp.name.clone(),
                make_input_value_f32_or_f16(&[1, 21, 3], flatten_kp21(target_kp), tgt_inp.elem_type)?,
            ),
        ];

        let outputs = {
            let mut sess = gen_sess.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, feeds)?
        };
        let (out_shape, out_data) = &outputs[0];
        Ok(Self::decode_512_bgr(out_shape, out_data))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn animate_portrait(
        &self,
        feature_volume_shape: &[usize],
        feature_volume: &[f32],
        source_motion: &MotionResult,
        target_motion: &MotionResult,
        gen_sess: &LoadedSession,
        stitcher_sess: Option<&LoadedSession>,
        eye_sess: Option<&LoadedSession>,
        lip_sess: Option<&LoadedSession>,
        source_eye_ratios: (f32, f32),
        target_eye_ratio: f32,
        source_lip_ratio: f32,
        target_lip_ratio: f32,
        expression_mimic_strength: f32,
        head_follow_strength: f32,
    ) -> Result<ImageBgr> {
        let exp_a = expression_mimic_strength.clamp(0.0, 1.0);
        let head_a = head_follow_strength.clamp(0.0, 1.0);

        let (p, y, r) = limit_angle(
            source_motion.pitch + head_a * (target_motion.pitch - source_motion.pitch),
            source_motion.yaw + head_a * (target_motion.yaw - source_motion.yaw),
            source_motion.roll + head_a * (target_motion.roll - source_motion.roll),
            ANGLE_MAX_DEG,
        );
        let r_out = create_rotation(p, y, r);
        let raw_exp: Vec<[f32; 3]> = source_motion
            .exp
            .iter()
            .zip(target_motion.exp.iter())
            .map(|(s, t)| {
                [
                    (1.0 - exp_a) * s[0] + exp_a * t[0],
                    (1.0 - exp_a) * s[1] + exp_a * t[1],
                    (1.0 - exp_a) * s[2] + exp_a * t[2],
                ]
            })
            .collect();
        let exp_out = limit_expression(&raw_exp);
        let t_out = [
            (1.0 - head_a) * source_motion.translation[0] + head_a * target_motion.translation[0],
            (1.0 - head_a) * source_motion.translation[1] + head_a * target_motion.translation[1],
            (1.0 - head_a) * source_motion.translation[2] + head_a * target_motion.translation[2],
        ];
        let s_out = (1.0 - 0.35 * head_a) * source_motion.scale
            + (0.35 * head_a) * target_motion.scale;

        let x_s = &source_motion.canonical_kp;
        let mut x_d = MotionResult::compute_canonical_kp(
            &source_motion.kp,
            &r_out,
            &exp_out,
            s_out,
            t_out,
        );

        let eye_d = self.apply_eye_retarget(eye_sess, x_s, source_eye_ratios, target_eye_ratio, exp_a);
        let lip_d = self.apply_lip_retarget(lip_sess, x_s, source_lip_ratio, target_lip_ratio, exp_a);
        for i in 0..21 {
            x_d[i][0] += eye_d[i][0] + lip_d[i][0];
            x_d[i][1] += eye_d[i][1] + lip_d[i][1];
            x_d[i][2] += eye_d[i][2] + lip_d[i][2];
        }

        let x_stitched = self.run_stitcher(stitcher_sess, x_s, &x_d, true)?;
        self.generate_portrait(
            gen_sess,
            feature_volume_shape,
            feature_volume,
            &x_stitched,
            x_s,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_expression(
        &self,
        swapped_crop_512_bgr: &ImageBgr,
        target_crop_512_bgr: &ImageBgr,
        feat_sess: &LoadedSession,
        mot_sess: &LoadedSession,
        gen_sess: &LoadedSession,
        stitcher_sess: Option<&LoadedSession>,
        eye_sess: Option<&LoadedSession>,
        lip_sess: Option<&LoadedSession>,
        swapped_kps68_512: Option<&[[f32; 2]]>,
        target_kps68_512: Option<&[[f32; 2]]>,
        expression_mimic_strength: f32,
    ) -> Result<ImageBgr> {
        let alpha = expression_mimic_strength.clamp(0.0, 1.0);
        if alpha <= 0.001 {
            return Ok(swapped_crop_512_bgr.clone());
        }

        let (fv_shape, fv) = self.extract_feature_volume(feat_sess, swapped_crop_512_bgr)?;
        let m_swap = self.extract_motion(mot_sess, swapped_crop_512_bgr)?;
        let m_tgt = self.extract_motion(mot_sess, target_crop_512_bgr)?;

        let mut raw_exp = Vec::with_capacity(21);
        for i in 0..21 {
            let pose_w = if POSE_LOCKED_KP_INDICES.contains(&i) {
                0.0
            } else {
                alpha
            };
            raw_exp.push([
                m_swap.exp[i][0] + (m_tgt.exp[i][0] - m_swap.exp[i][0]) * pose_w,
                m_swap.exp[i][1] + (m_tgt.exp[i][1] - m_swap.exp[i][1]) * pose_w,
                m_swap.exp[i][2] + (m_tgt.exp[i][2] - m_swap.exp[i][2]) * pose_w,
            ]);
        }
        let exp_out = limit_expression(&raw_exp);
        let x_s = &m_swap.canonical_kp;
        let mut x_d = MotionResult::compute_canonical_kp(
            &m_swap.kp,
            &m_swap.rotation,
            &exp_out,
            m_swap.scale,
            m_swap.translation,
        );

        if target_kps68_512.is_some() {
            let src_eye = compute_eye_ratios_68(swapped_kps68_512);
            let tgt_pair = compute_eye_ratios_68(target_kps68_512);
            let tgt_eye = (tgt_pair.0 + tgt_pair.1) * 0.5;
            let eye_d = self.apply_eye_retarget(eye_sess, x_s, src_eye, tgt_eye, alpha);

            let src_lip = compute_lip_ratio_68(swapped_kps68_512);
            let tgt_lip = compute_lip_ratio_68(target_kps68_512);
            let lip_d = self.apply_lip_retarget(lip_sess, x_s, src_lip, tgt_lip, alpha);

            for i in 0..21 {
                x_d[i][0] += eye_d[i][0] + lip_d[i][0];
                x_d[i][1] += eye_d[i][1] + lip_d[i][1];
                x_d[i][2] += eye_d[i][2] + lip_d[i][2];
            }
        }

        let x_stitched = self.run_stitcher(stitcher_sess, x_s, &x_d, false)?;
        self.generate_portrait(gen_sess, &fv_shape, &fv, &x_stitched, x_s)
    }
}
