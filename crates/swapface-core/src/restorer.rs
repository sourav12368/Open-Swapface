use std::collections::HashMap;

use ort::session::SessionInputValue;
use ort::value::{Tensor, TensorElementType};
use rayon::prelude::*;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32};
use crate::error::{Result, SwapError};
use crate::imgproc::{resize_bgr, resize_mask, ImageBgr, ImageF32, Interpolation, MaskF32};
use crate::masker::{fast_gaussian_blur_channels, fast_resize_bgr_cubic};
use crate::vram::LoadedSession;

/// ONNX 512x512 face restorer (GFPGAN v1.4 FP32 / CodeFormer) with frequency-split blending
/// and subtle motion-gated skin temporal stabilization (`<= 0.15`) keyed by `track_id: u64`.
#[derive(Debug, Default)]
pub struct FaceRestorer {
    prev_restored: HashMap<u64, ImageBgr>,
}

impl FaceRestorer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_temporal(&mut self) {
        self.prev_restored.clear();
    }

    /// Restore a square face crop via GFPGAN (FP32 `[-1, 1]`) and blend with original by `strength`
    /// using frequency-split low/high-pass blending.
    pub fn restore_crop(
        &self,
        loaded: &LoadedSession,
        face_bgr: &ImageBgr,
        strength: f32,
        fidelity_weight: f32,
    ) -> Result<ImageBgr> {
        let alpha = strength.clamp(0.0, 1.0);
        if alpha <= 0.001 || face_bgr.width == 0 || face_bgr.height == 0 {
            return Ok(face_bgr.clone());
        }

        let img_inp = loaded
            .primary_input()
            .ok_or_else(|| SwapError::Inference("Restorer missing primary input".into()))?;
        let target_size = if img_inp.shape.len() == 4 && img_inp.shape[2] > 0 {
            img_inp.shape[2] as usize
        } else {
            512
        };

        let resized = if face_bgr.width == target_size && face_bgr.height == target_size {
            std::borrow::Cow::Borrowed(face_bgr)
        } else {
            std::borrow::Cow::Owned(fast_resize_bgr_cubic(face_bgr, target_size, target_size))
        };

        let plane = target_size * target_size;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let inv_127_5 = 1.0f32 / 127.5;
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            c0[i] = px[2] as f32 * inv_127_5 - 1.0;
            c1[i] = px[1] as f32 * inv_127_5 - 1.0;
            c2[i] = px[0] as f32 * inv_127_5 - 1.0;
        }

        let inp_val =
            make_input_value_f32_or_f16(&[1, 3, target_size, target_size], nchw, img_inp.elem_type)?;
        let mut feeds: Vec<(String, SessionInputValue<'static>)> =
            vec![(img_inp.name.clone(), inp_val)];

        if loaded.inputs.len() > 1 {
            let w_inp = &loaded.inputs[1];
            let w_val = match w_inp.elem_type {
                TensorElementType::Float64 => {
                    let t = Tensor::from_array((vec![1usize], vec![fidelity_weight as f64]))?;
                    SessionInputValue::from(t)
                }
                _ => {
                    let t = Tensor::from_array((vec![1usize], vec![fidelity_weight]))?;
                    SessionInputValue::from(t)
                }
            };
            feeds.push((w_inp.name.clone(), w_val));
        }

        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, feeds)?
        };

        let (out_shape, pred) = &outputs[0];
        let (oh, ow) = match out_shape.as_slice() {
            [1, 3, h, w] => (*h, *w),
            [3, h, w] => (*h, *w),
            _ => (target_size, target_size),
        };
        let o_plane = oh * ow;
        if pred.len() < 3 * o_plane {
            return Err(SwapError::Inference(format!(
                "Restorer output length {} < expected {}",
                pred.len(),
                3 * o_plane
            )));
        }

        let mut p_min = f32::INFINITY;
        for &v in &pred[..3 * o_plane] {
            if v.is_finite() {
                p_min = p_min.min(v);
            }
        }
        let is_neg1_1 = p_min < -0.05;

        let mut restored_data = vec![0u8; o_plane * 3];
        let ch_r = &pred[0..o_plane];
        let ch_g = &pred[o_plane..2 * o_plane];
        let ch_b = &pred[2 * o_plane..3 * o_plane];

        restored_data
            .par_chunks_mut(ow * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let row_off = y * ow;
                for x in 0..ow {
                    let i = row_off + x;
                    let mut r = ch_r[i];
                    let mut g = ch_g[i];
                    let mut b = ch_b[i];
                    if !r.is_finite() { r = 0.0; }
                    if !g.is_finite() { g = 0.0; }
                    if !b.is_finite() { b = 0.0; }
                    if is_neg1_1 {
                        r = (r + 1.0) * 0.5;
                        g = (g + 1.0) * 0.5;
                        b = (b + 1.0) * 0.5;
                    }
                    let o = x * 3;
                    row[o] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[o + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    row[o + 2] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        let restored_bgr = ImageBgr {
            width: ow,
            height: oh,
            data: restored_data,
        };

        if alpha >= 0.999 {
            return Ok(restored_bgr);
        }

        let res_for_blend = if resized.width == ow && resized.height == oh {
            std::borrow::Cow::Borrowed(resized.as_ref())
        } else {
            std::borrow::Cow::Owned(resize_bgr(&resized, ow, oh, Interpolation::Linear))
        };

        // Frequency-split blend: low-frequency identity/tone by `alpha`, crisp high-pass by `hi_alpha`
        let hi_alpha = (alpha * 1.42).min(1.0);
        let res_f = res_for_blend.to_f32();
        let rst_f = restored_bgr.to_f32();
        let res_low_data = fast_gaussian_blur_channels(&res_f.data, ow, oh, 3, 0, 3.2);
        let rst_low_data = fast_gaussian_blur_channels(&rst_f.data, ow, oh, 3, 0, 3.2);

        let mut blended_data = vec![0.0f32; res_f.data.len()];
        blended_data
            .par_iter_mut()
            .zip(res_f.data.par_iter())
            .zip(rst_f.data.par_iter())
            .zip(res_low_data.par_iter())
            .zip(rst_low_data.par_iter())
            .for_each(|((((out, &rf), &gf), &rl), &gl)| {
                let low = rl * (1.0 - alpha) + gl * alpha;
                let hi = (rf - rl) * (1.0 - hi_alpha) + (gf - gl) * hi_alpha;
                *out = low + hi;
            });

        Ok(ImageF32 {
            width: ow,
            height: oh,
            channels: 3,
            data: blended_data,
        }
        .to_bgr_u8())
    }

    /// Subtle motion-gated skin temporal stabilizer (`<= 0.15` blend weight, keyed by `track_id: u64`)
    /// to suppress GFPGAN micro-shimmer without ghosting on head/mouth movement.
    pub fn stabilize_skin_temporal(
        &mut self,
        crop_bgr: &ImageBgr,
        skin_mask: Option<&MaskF32>,
        track_id: Option<u64>,
        temporal_alpha: f32,
    ) -> ImageBgr {
        let Some(tid) = track_id else {
            return crop_bgr.clone();
        };
        let t_alpha = temporal_alpha.clamp(0.0, 1.0);
        if t_alpha <= 0.01 || crop_bgr.width == 0 || crop_bgr.height == 0 {
            return crop_bgr.clone();
        }

        let Some(prev) = self.prev_restored.get(&tid) else {
            self.prev_restored.insert(tid, crop_bgr.clone());
            return crop_bgr.clone();
        };
        if prev.width != crop_bgr.width || prev.height != crop_bgr.height {
            self.prev_restored.insert(tid, crop_bgr.clone());
            return crop_bgr.clone();
        }

        let w = crop_bgr.width;
        let h = crop_bgr.height;
        let n_px = w * h;
        let skin_owned = skin_mask.map(|sm| {
            if sm.width != w || sm.height != h {
                resize_mask(sm, w, h)
            } else {
                sm.clone()
            }
        });

        let mut skin_diff_sum = 0.0f32;
        let mut skin_cnt = 0usize;
        for i in 0..n_px {
            let sw = skin_owned
                .as_ref()
                .map(|m| m.data[i])
                .unwrap_or(1.0);
            if sw > 0.35 {
                let o = i * 3;
                let db = (crop_bgr.data[o] as f32 - prev.data[o] as f32).abs();
                let dg = (crop_bgr.data[o + 1] as f32 - prev.data[o + 1] as f32).abs();
                let dr = (crop_bgr.data[o + 2] as f32 - prev.data[o + 2] as f32).abs();
                skin_diff_sum += (db + dg + dr) * (1.0 / 3.0);
                skin_cnt += 1;
            }
        }
        let mean_skin_diff = if skin_cnt > 0 {
            skin_diff_sum / skin_cnt as f32
        } else {
            0.0
        };

        // Scene cut or rapid motion: snap immediately without trailing ghost
        if mean_skin_diff > 14.0 {
            self.prev_restored.insert(tid, crop_bgr.clone());
            return crop_bgr.clone();
        }

        let max_blend = 0.15 * t_alpha;
        let mut out_data = vec![0u8; crop_bgr.data.len()];
        for i in 0..n_px {
            let sw = skin_owned
                .as_ref()
                .map(|m| m.data[i].clamp(0.0, 1.0))
                .unwrap_or(0.85);
            let o = i * 3;
            let db = (crop_bgr.data[o] as f32 - prev.data[o] as f32).abs();
            let dg = (crop_bgr.data[o + 1] as f32 - prev.data[o + 1] as f32).abs();
            let dr = (crop_bgr.data[o + 2] as f32 - prev.data[o + 2] as f32).abs();
            let max_d = db.max(dg).max(dr);
            let motion_gate = (1.0 - max_d / 22.0).clamp(0.0, 1.0);
            let blend_prev = (max_blend * motion_gate * sw).clamp(0.0, 0.15);
            let blend_curr = 1.0 - blend_prev;
            for c in 0..3 {
                let v = crop_bgr.data[o + c] as f32 * blend_curr
                    + prev.data[o + c] as f32 * blend_prev;
                out_data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
            }
        }

        let out = ImageBgr {
            width: w,
            height: h,
            data: out_data,
        };
        self.prev_restored.insert(tid, out.clone());
        out
    }
}
