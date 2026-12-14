use std::collections::HashMap;
use std::sync::Arc;

use half::f16;
use ndarray::Array4;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType};

use crate::error::{Result, SwapError};
use crate::imgproc::{
    estimate_face_pose_5pt, kps_are_geometrically_valid, resize_bgr, rotation_matrix_2d,
    warp_affine_bgr, Affine2x3, BorderMode, ImageBgr, Interpolation,
};
use crate::vram::LoadedSession;

/// Single detected face with bbox `[x1, y1, x2, y2]`, confidence, 5-pt/68-pt landmarks, and persistent `track_id`.
#[derive(Clone, Debug)]
pub struct DetectedFace {
    pub bbox: [f32; 4],
    pub score: f32,
    pub kps5: [[f32; 2]; 5],
    pub kps68: Option<Vec<[f32; 2]>>,
    pub kps_scores: Option<[f32; 5]>,
    pub pose_roll_deg: f32,
    pub detector_id: String,
    pub track_id: Option<u64>,
}

impl DetectedFace {
    #[inline]
    pub fn area(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0) * (self.bbox[3] - self.bbox[1]).max(0.0)
    }

    #[inline]
    pub fn diag(&self) -> f32 {
        let w = (self.bbox[2] - self.bbox[0]).max(1.0);
        let h = (self.bbox[3] - self.bbox[1]).max(1.0);
        w.hypot(h)
    }
}

/// Build an ORT `SessionInputValue` matching the runtime-detected `TensorElementType` (`Float32` or `Float16`).
pub(crate) fn make_input_value_f32_or_f16(
    shape: &[usize],
    data_f32: Vec<f32>,
    elem_type: TensorElementType,
) -> Result<SessionInputValue<'static>> {
    match elem_type {
        TensorElementType::Float16 => {
            let f16_data: Vec<f16> = data_f32.into_iter().map(f16::from_f32).collect();
            let t = Tensor::from_array((shape.to_vec(), f16_data))?;
            Ok(SessionInputValue::from(t))
        }
        TensorElementType::Float64 => {
            let f64_data: Vec<f64> = data_f32.into_iter().map(|v| v as f64).collect();
            let t = Tensor::from_array((shape.to_vec(), f64_data))?;
            Ok(SessionInputValue::from(t))
        }
        _ => {
            let t = Tensor::from_array((shape.to_vec(), data_f32))?;
            Ok(SessionInputValue::from(t))
        }
    }
}

/// Extract any floating-point ORT `DynValue` tensor (`Float32`, `Float16`, or `Float64`) into `(shape, Vec<f32>)`.
pub(crate) fn extract_tensor_f32(val: &DynValue) -> Result<(Vec<usize>, Vec<f32>)> {
    if let Ok((shape, slice)) = val.try_extract_tensor::<f32>() {
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        return Ok((dims, slice.to_vec()));
    }
    if let Ok((shape, slice)) = val.try_extract_tensor::<f16>() {
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        return Ok((dims, slice.iter().map(|x| x.to_f32()).collect()));
    }
    if let Ok((shape, slice)) = val.try_extract_tensor::<f64>() {
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        return Ok((dims, slice.iter().map(|&x| x as f32).collect()));
    }
    Err(SwapError::Inference(format!(
        "Unsupported ORT output tensor dtype: {:?}",
        val.dtype()
    )))
}

/// Run an ORT `Session` with named inputs and return all outputs decoded to `(shape, Vec<f32>)`.
pub(crate) fn run_session_f32(
    sess: &mut Session,
    feeds: Vec<(String, SessionInputValue<'static>)>,
) -> Result<Vec<(Vec<usize>, Vec<f32>)>> {
    let outputs = sess.run(feeds)?;
    let mut out = Vec::with_capacity(outputs.len());
    for i in 0..outputs.len() {
        out.push(extract_tensor_f32(&outputs[i])?);
    }
    Ok(out)
}

#[inline]
pub fn bbox_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let iw = (xx2 - xx1).max(0.0);
    let ih = (yy2 - yy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let denom = area_a + area_b - inter;
    if denom > 1e-6 {
        inter / denom
    } else {
        0.0
    }
}

pub fn estimate_kps_from_bbox(bbox: &[f32; 4]) -> [[f32; 2]; 5] {
    let [x1, y1, x2, y2] = *bbox;
    let w = (x2 - x1).max(1.0);
    let h = (y2 - y1).max(1.0);
    [
        [x1 + 0.34 * w, y1 + 0.38 * h],
        [x1 + 0.66 * w, y1 + 0.38 * h],
        [x1 + 0.50 * w, y1 + 0.58 * h],
        [x1 + 0.36 * w, y1 + 0.78 * h],
        [x1 + 0.64 * w, y1 + 0.78 * h],
    ]
}

fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_thresh: f32) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let areas: Vec<f32> = boxes
        .iter()
        .map(|b| (b[2] - b[0] + 1.0).max(0.0) * (b[3] - b[1] + 1.0).max(0.0))
        .collect();

    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for pos in 0..order.len() {
        let i = order[pos];
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        let bi = boxes[i];
        for &j in &order[pos + 1..] {
            if suppressed[j] {
                continue;
            }
            let bj = boxes[j];
            let xx1 = bi[0].max(bj[0]);
            let yy1 = bi[1].max(bj[1]);
            let xx2 = bi[2].min(bj[2]);
            let yy2 = bi[3].min(bj[3]);
            let iw = (xx2 - xx1 + 1.0).max(0.0);
            let ih = (yy2 - yy1 + 1.0).max(0.0);
            let inter = iw * ih;
            let ovr = inter / (areas[i] + areas[j] - inter).max(1e-6);
            if ovr > iou_thresh {
                suppressed[j] = true;
            }
        }
    }
    keep
}

fn rotate_image_bound(image: &ImageBgr, angle_deg: f32) -> (ImageBgr, Affine2x3) {
    let w = image.width as f32;
    let h = image.height as f32;
    let cx = w * 0.5;
    let cy = h * 0.5;
    let mut mat = rotation_matrix_2d([cx, cy], angle_deg, 1.0);
    let cos_a = mat.m[0][0].abs();
    let sin_a = mat.m[0][1].abs();
    let new_w = ((h * sin_a + w * cos_a).ceil() as usize).max(1);
    let new_h = ((h * cos_a + w * sin_a).ceil() as usize).max(1);
    mat.m[0][2] += new_w as f32 * 0.5 - cx;
    mat.m[1][2] += new_h as f32 * 0.5 - cy;
    let rotated = warp_affine_bgr(
        image,
        &mat,
        new_w,
        new_h,
        Interpolation::Linear,
        BorderMode::Replicate,
    );
    let m_inv = mat.invert().unwrap_or_else(Affine2x3::identity);
    (rotated, m_inv)
}

fn map_face_affine(
    face: &DetectedFace,
    m_inv: &Affine2x3,
    orig_w: usize,
    orig_h: usize,
) -> Option<DetectedFace> {
    let [x1, y1, x2, y2] = face.bbox;
    let corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
    let mapped_c = m_inv.transform_points(&corners);
    let fw = orig_w as f32;
    let fh = orig_h as f32;
    let nx1 = mapped_c
        .iter()
        .map(|p| p[0])
        .fold(f32::INFINITY, f32::min)
        .clamp(0.0, fw);
    let ny1 = mapped_c
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min)
        .clamp(0.0, fh);
    let nx2 = mapped_c
        .iter()
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max)
        .clamp(0.0, fw);
    let ny2 = mapped_c
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max)
        .clamp(0.0, fh);
    if (nx2 - nx1) < 4.0 || (ny2 - ny1) < 4.0 {
        return None;
    }

    let mut mapped_kps = [[0.0f32; 2]; 5];
    for (i, &pt) in face.kps5.iter().enumerate() {
        let p = m_inv.transform_point(pt);
        mapped_kps[i] = [p[0].clamp(0.0, fw), p[1].clamp(0.0, fh)];
    }
    let (roll_deg, _, _) = estimate_face_pose_5pt(&mapped_kps);
    let mapped_kps68 = face
        .kps68
        .as_ref()
        .map(|k68| m_inv.transform_points(k68));

    Some(DetectedFace {
        bbox: [nx1, ny1, nx2, ny2],
        score: face.score,
        kps5: mapped_kps,
        kps68: mapped_kps68,
        kps_scores: face.kps_scores,
        pose_roll_deg: roll_deg,
        detector_id: face.detector_id.clone(),
        track_id: face.track_id,
    })
}

/// Detection options controlling multi-scale, rotated fallback, and crop refinement.
#[derive(Clone, Debug)]
pub struct DetectOptions {
    pub score_thresh: f32,
    pub iou_thresh: f32,
    pub max_faces: usize,
    pub multi_scale: bool,
    pub retry_rotated: bool,
    pub refine_crops: bool,
}

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            score_thresh: 0.42,
            iou_thresh: 0.40,
            max_faces: 16,
            multi_scale: true,
            retry_rotated: true,
            refine_crops: true,
        }
    }
}

/// SCRFD (2.5G/10G) & YOLOv8n-Face ONNX detector with ROI hints, multi-scale, rotated fallback, and WBF fusion.
pub struct FaceDetector {
    default_det_size: (usize, usize),
    anchor_cache: HashMap<(usize, usize, usize, usize), Vec<[f32; 2]>>,
}

impl Default for FaceDetector {
    fn default() -> Self {
        Self::new((640, 640))
    }
}

impl FaceDetector {
    pub fn new(default_det_size: (usize, usize)) -> Self {
        Self {
            default_det_size,
            anchor_cache: HashMap::new(),
        }
    }

    fn has_dynamic_hw(loaded: &LoadedSession) -> bool {
        let Some(inp) = loaded.primary_input() else {
            return false;
        };
        inp.shape.len() == 4 && (inp.shape[2] <= 0 || inp.shape[3] <= 0)
    }

    fn resolve_input_hw(
        &self,
        loaded: &LoadedSession,
        override_hw: Option<(usize, usize)>,
    ) -> (usize, usize) {
        if let Some(inp) = loaded.primary_input() {
            if inp.shape.len() == 4 && inp.shape[2] > 0 && inp.shape[3] > 0 {
                return (inp.shape[2] as usize, inp.shape[3] as usize);
            }
        }
        if let Some((h, w)) = override_hw {
            return (h, w);
        }
        if let Some(serde_json::Value::Array(arr)) = loaded.model.preprocess.get("input_hw") {
            if arr.len() == 2 {
                if let (Some(h), Some(w)) = (arr[0].as_u64(), arr[1].as_u64()) {
                    if h > 0 && w > 0 {
                        return (h as usize, w as usize);
                    }
                }
            }
        }
        self.default_det_size
    }

    fn get_anchors(
        &mut self,
        height: usize,
        width: usize,
        stride: usize,
        num_anchors: usize,
    ) -> &[[f32; 2]] {
        let key = (height, width, stride, num_anchors);
        self.anchor_cache.entry(key).or_insert_with(|| {
            let mut anchors = Vec::with_capacity(height * width * num_anchors);
            let s = stride as f32;
            for y in 0..height {
                let py = y as f32 * s;
                for x in 0..width {
                    let px = x as f32 * s;
                    for _ in 0..num_anchors {
                        anchors.push([px, py]);
                    }
                }
            }
            anchors
        })
    }

    fn run_raw_inference(
        &mut self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        score_thresh: f32,
        iou_thresh: f32,
        max_faces: usize,
        override_hw: Option<(usize, usize)>,
    ) -> Result<(Vec<DetectedFace>, bool)> {
        if image.width == 0 || image.height == 0 {
            return Ok((Vec::new(), false));
        }
        let orig_w = image.width;
        let orig_h = image.height;
        let (in_h, in_w) = self.resolve_input_hw(loaded, override_hw);

        let scale = (in_w as f32 / orig_w as f32).min(in_h as f32 / orig_h as f32);
        let new_w = ((orig_w as f32 * scale).round() as usize).max(1).min(in_w);
        let new_h = ((orig_h as f32 * scale).round() as usize).max(1).min(in_h);
        let resized = resize_bgr(image, new_w, new_h, Interpolation::Linear);

        let input_range = loaded
            .model
            .preprocess
            .get("input_range")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_yolo = loaded.model.id.to_ascii_lowercase().contains("yolo") || input_range == "0_1";
        let swap_rb = loaded
            .model
            .preprocess
            .get("color_space")
            .and_then(|v| v.as_str())
            .map(|s| !s.eq_ignore_ascii_case("bgr"))
            .unwrap_or(true);

        let pad_val = if is_yolo { 114u8 } else { 0u8 };
        let mut nchw = Array4::<f32>::zeros((1, 3, in_h, in_w));
        let (scale_f, bias_f) = if is_yolo {
            (1.0f32 / 255.0, 0.0f32)
        } else {
            (1.0f32 / 128.0, -127.5 / 128.0)
        };
        let pad_norm = pad_val as f32 * scale_f + bias_f;
        if pad_val != 0 {
            nchw.fill(pad_norm);
        } else {
            nchw.fill(bias_f);
        }

        let plane_size = in_h * in_w;
        let raw_slice = nchw.as_slice_mut().expect("Array4 is contiguous");
        let (c0, rest) = raw_slice.split_at_mut(plane_size);
        let (c1, c2) = rest.split_at_mut(plane_size);
        let planes = [c0, c1, c2];

        for y in 0..new_h {
            let src_row = &resized.data[y * new_w * 3..(y + 1) * new_w * 3];
            let dst_off = y * in_w;
            for x in 0..new_w {
                let b = src_row[x * 3] as f32;
                let g = src_row[x * 3 + 1] as f32;
                let r = src_row[x * 3 + 2] as f32;
                let (p0, p1, p2) = if swap_rb { (r, g, b) } else { (b, g, r) };
                planes[0][dst_off + x] = p0 * scale_f + bias_f;
                planes[1][dst_off + x] = p1 * scale_f + bias_f;
                planes[2][dst_off + x] = p2 * scale_f + bias_f;
            }
        }

        let inp_meta = loaded
            .primary_input()
            .ok_or_else(|| SwapError::Inference("Detector missing primary input".into()))?;
        let inp_val =
            make_input_value_f32_or_f16(&[1, 3, in_h, in_w], nchw.into_raw_vec_and_offset().0, inp_meta.elem_type)?;

        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };

        let is_spatial_real = is_yolo || matches!(outputs.len(), 6 | 9 | 10 | 15);
        let faces = self.decode_outputs(
            &outputs,
            in_h,
            in_w,
            scale,
            orig_w,
            orig_h,
            score_thresh,
            iou_thresh,
            max_faces,
            is_yolo,
            &loaded.model.id,
        );
        Ok((faces, is_spatial_real))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_outputs(
        &mut self,
        outputs: &[(Vec<usize>, Vec<f32>)],
        in_h: usize,
        in_w: usize,
        det_scale: f32,
        orig_w: usize,
        orig_h: usize,
        score_thresh: f32,
        iou_thresh: f32,
        max_faces: usize,
        is_yolo: bool,
        detector_id: &str,
    ) -> Vec<DetectedFace> {
        let fw = orig_w as f32;
        let fh = orig_h as f32;

        if outputs.len() == 1 {
            let (shape, data) = &outputs[0];
            let (rows, cols, transposed) = match shape.as_slice() {
                [1, a, b] => (*a, *b, is_yolo || (*a == 15 || *a == 20) && *b > *a),
                [a, b] => (*a, *b, is_yolo || (*a == 15 || *a == 20) && *b > *a),
                _ => return Vec::new(),
            };
            let (n_cand, feat_dim) = if transposed { (cols, rows) } else { (rows, cols) };
            if feat_dim < 5 || n_cand == 0 {
                return Vec::new();
            }

            let get_val = |r: usize, c: usize| -> f32 {
                if transposed {
                    data[c * n_cand + r]
                } else {
                    data[r * feat_dim + c]
                }
            };

            let mut raw_min = f32::INFINITY;
            let mut raw_max = f32::NEG_INFINITY;
            for r in 0..n_cand {
                let s = get_val(r, 4);
                raw_min = raw_min.min(s);
                raw_max = raw_max.max(s);
            }
            let need_sigmoid = raw_min < -0.05 || raw_max > 1.05;

            let mut boxes = Vec::new();
            let mut scores = Vec::new();
            let mut kps_list = Vec::new();
            let mut kps_scores_list = Vec::new();

            if is_yolo || feat_dim == 20 || (feat_dim == 15 && transposed) {
                for r in 0..n_cand {
                    let mut score = get_val(r, 4);
                    if need_sigmoid {
                        score = 1.0 / (1.0 + (-score.clamp(-20.0, 20.0)).exp());
                    }
                    if score < score_thresh {
                        continue;
                    }
                    let cx = get_val(r, 0);
                    let cy = get_val(r, 1);
                    let bw = get_val(r, 2);
                    let bh = get_val(r, 3);
                    let x1 = ((cx - bw * 0.5) / det_scale).clamp(0.0, fw);
                    let y1 = ((cy - bh * 0.5) / det_scale).clamp(0.0, fh);
                    let x2 = ((cx + bw * 0.5) / det_scale).clamp(0.0, fw);
                    let y2 = ((cy + bh * 0.5) / det_scale).clamp(0.0, fh);
                    if (x2 - x1) < 4.0 || (y2 - y1) < 4.0 {
                        continue;
                    }
                    let bbox = [x1, y1, x2, y2];
                    let mut kps5 = [[0.0f32; 2]; 5];
                    let mut k_scores = None;
                    if feat_dim >= 20 {
                        let mut ks = [0.0f32; 5];
                        for k in 0..5 {
                            kps5[k] = [
                                (get_val(r, 5 + k * 3) / det_scale).clamp(0.0, fw),
                                (get_val(r, 5 + k * 3 + 1) / det_scale).clamp(0.0, fh),
                            ];
                            ks[k] = get_val(r, 5 + k * 3 + 2).clamp(0.0, 1.0);
                        }
                        k_scores = Some(ks);
                    } else if feat_dim >= 15 {
                        for k in 0..5 {
                            kps5[k] = [
                                (get_val(r, 5 + k * 2) / det_scale).clamp(0.0, fw),
                                (get_val(r, 5 + k * 2 + 1) / det_scale).clamp(0.0, fh),
                            ];
                        }
                    } else {
                        kps5 = estimate_kps_from_bbox(&bbox);
                    }
                    boxes.push(bbox);
                    scores.push(score);
                    kps_list.push(kps5);
                    kps_scores_list.push(k_scores);
                }
            } else {
                for r in 0..n_cand {
                    let score = get_val(r, 4);
                    if score < score_thresh {
                        continue;
                    }
                    let bbox = [
                        (get_val(r, 0) / det_scale).clamp(0.0, fw),
                        (get_val(r, 1) / det_scale).clamp(0.0, fh),
                        (get_val(r, 2) / det_scale).clamp(0.0, fw),
                        (get_val(r, 3) / det_scale).clamp(0.0, fh),
                    ];
                    if (bbox[2] - bbox[0]) < 2.0 || (bbox[3] - bbox[1]) < 2.0 {
                        continue;
                    }
                    let kps5 = if feat_dim >= 15 {
                        let mut arr = [[0.0f32; 2]; 5];
                        for k in 0..5 {
                            arr[k] = [
                                (get_val(r, 5 + k * 2) / det_scale).clamp(0.0, fw),
                                (get_val(r, 5 + k * 2 + 1) / det_scale).clamp(0.0, fh),
                            ];
                        }
                        arr
                    } else {
                        estimate_kps_from_bbox(&bbox)
                    };
                    boxes.push(bbox);
                    scores.push(score);
                    kps_list.push(kps5);
                    kps_scores_list.push(None);
                }
            }

            let keep = nms(&boxes, &scores, iou_thresh);
            return keep
                .into_iter()
                .take(max_faces)
                .map(|i| {
                    let (roll_deg, _, _) = estimate_face_pose_5pt(&kps_list[i]);
                    DetectedFace {
                        bbox: boxes[i],
                        score: scores[i],
                        kps5: kps_list[i],
                        kps68: None,
                        kps_scores: kps_scores_list[i],
                        pose_roll_deg: roll_deg,
                        detector_id: detector_id.to_string(),
                        track_id: None,
                    }
                })
                .collect();
        }

        if matches!(outputs.len(), 6 | 9 | 10 | 15) {
            let fmc = if matches!(outputs.len(), 6 | 9) { 3 } else { 5 };
            let strides: &[usize] = if fmc == 3 {
                &[8, 16, 32]
            } else {
                &[8, 16, 32, 64, 128]
            };
            let use_kps = matches!(outputs.len(), 9 | 15);

            let mut all_boxes = Vec::new();
            let mut all_scores = Vec::new();
            let mut all_kps = Vec::new();

            for (idx, &stride) in strides.iter().enumerate() {
                let s_data = &outputs[idx].1;
                if s_data.is_empty() {
                    continue;
                }
                let mut s_min = f32::INFINITY;
                let mut s_max = f32::NEG_INFINITY;
                for &v in s_data {
                    s_min = s_min.min(v);
                    s_max = s_max.max(v);
                }
                let need_sig = s_min < -0.05 || s_max > 1.05;

                let bbox_preds = &outputs[idx + fmc].1;
                let feat_h = (in_h / stride).max(1);
                let feat_w = (in_w / stride).max(1);
                let num_anchors = (s_data.len() / (feat_h * feat_w).max(1)).max(1);
                let anchors = self.get_anchors(feat_h, feat_w, stride, num_anchors);
                if anchors.len() != s_data.len() || bbox_preds.len() < anchors.len() * 4 {
                    continue;
                }

                let kps_preds = if use_kps {
                    Some(&outputs[idx + fmc * 2].1)
                } else {
                    None
                };
                let stride_f = stride as f32;

                for (a_idx, &anc) in anchors.iter().enumerate() {
                    let mut sc = s_data[a_idx];
                    if need_sig {
                        sc = 1.0 / (1.0 + (-sc.clamp(-20.0, 20.0)).exp());
                    }
                    if sc < score_thresh {
                        continue;
                    }
                    let bp = &bbox_preds[a_idx * 4..a_idx * 4 + 4];
                    let x1 = ((anc[0] - bp[0] * stride_f) / det_scale).clamp(0.0, fw);
                    let y1 = ((anc[1] - bp[1] * stride_f) / det_scale).clamp(0.0, fh);
                    let x2 = ((anc[0] + bp[2] * stride_f) / det_scale).clamp(0.0, fw);
                    let y2 = ((anc[1] + bp[3] * stride_f) / det_scale).clamp(0.0, fh);
                    if (x2 - x1) < 4.0 || (y2 - y1) < 4.0 {
                        continue;
                    }
                    let bbox = [x1, y1, x2, y2];
                    let kps5 = if let Some(kp_vec) = kps_preds {
                        let kp = &kp_vec[a_idx * 10..a_idx * 10 + 10];
                        let mut arr = [[0.0f32; 2]; 5];
                        for k in 0..5 {
                            arr[k] = [
                                ((anc[0] + kp[k * 2] * stride_f) / det_scale).clamp(0.0, fw),
                                ((anc[1] + kp[k * 2 + 1] * stride_f) / det_scale).clamp(0.0, fh),
                            ];
                        }
                        arr
                    } else {
                        estimate_kps_from_bbox(&bbox)
                    };
                    all_boxes.push(bbox);
                    all_scores.push(sc);
                    all_kps.push(kps5);
                }
            }

            if all_boxes.is_empty() {
                return Vec::new();
            }
            let keep = nms(&all_boxes, &all_scores, iou_thresh);
            return keep
                .into_iter()
                .take(max_faces)
                .map(|i| {
                    let (roll_deg, _, _) = estimate_face_pose_5pt(&all_kps[i]);
                    DetectedFace {
                        bbox: all_boxes[i],
                        score: all_scores[i],
                        kps5: all_kps[i],
                        kps68: None,
                        kps_scores: None,
                        pose_roll_deg: roll_deg,
                        detector_id: detector_id.to_string(),
                        track_id: None,
                    }
                })
                .collect();
        }

        Vec::new()
    }

    fn fuse_detections(
        &self,
        candidates: Vec<DetectedFace>,
        iou_thresh: f32,
        max_faces: usize,
    ) -> Vec<DetectedFace> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut ordered = candidates;
        ordered.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut used = vec![false; ordered.len()];
        let mut fused = Vec::new();

        for i in 0..ordered.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            let top = &ordered[i];
            let mut cluster = vec![top];
            let top_eye = [
                top.kps5[1][0] - top.kps5[0][0],
                top.kps5[1][1] - top.kps5[0][1],
            ];
            let top_eye_norm = top_eye[0].hypot(top_eye[1]).max(1e-3);

            for j in (i + 1)..ordered.len() {
                if used[j] {
                    continue;
                }
                let other = &ordered[j];
                if bbox_iou(&top.bbox, &other.bbox) < iou_thresh {
                    continue;
                }
                let other_eye = [
                    other.kps5[1][0] - other.kps5[0][0],
                    other.kps5[1][1] - other.kps5[0][1],
                ];
                let other_eye_norm = other_eye[0].hypot(other_eye[1]).max(1e-3);
                let cos_ang = (top_eye[0] * other_eye[0] + top_eye[1] * other_eye[1])
                    / (top_eye_norm * other_eye_norm);
                if cos_ang >= 0.45 {
                    used[j] = true;
                    cluster.push(other);
                }
            }

            if cluster.len() == 1 {
                fused.push(top.clone());
            } else {
                let diag = top.diag();
                let mut compat = vec![top];
                for &c in &cluster[1..] {
                    if bbox_iou(&top.bbox, &c.bbox) >= iou_thresh.max(0.50) {
                        let kps_diff = (0..5)
                            .map(|k| (c.kps5[k][0] - top.kps5[k][0]).hypot(c.kps5[k][1] - top.kps5[k][1]))
                            .fold(0.0f32, f32::max);
                        if kps_diff <= diag * 0.14 {
                            compat.push(c);
                        }
                    }
                }
                if compat.len() == 1 {
                    fused.push(top.clone());
                } else {
                    let weights: Vec<f32> = compat
                        .iter()
                        .map(|c| (c.score * c.score).max(1e-4))
                        .collect();
                    let w_sum: f32 = weights.iter().sum();
                    let mut w_bbox = [0.0f32; 4];
                    let mut w_kps = [[0.0f32; 2]; 5];
                    for (&c, &wt) in compat.iter().zip(weights.iter()) {
                        let wn = wt / w_sum;
                        for b_i in 0..4 {
                            w_bbox[b_i] += c.bbox[b_i] * wn;
                        }
                        for k_i in 0..5 {
                            w_kps[k_i][0] += c.kps5[k_i][0] * wn;
                            w_kps[k_i][1] += c.kps5[k_i][1] * wn;
                        }
                    }
                    let (roll_deg, _, _) = estimate_face_pose_5pt(&w_kps);
                    fused.push(DetectedFace {
                        bbox: w_bbox,
                        score: top.score,
                        kps5: w_kps,
                        kps68: top.kps68.clone(),
                        kps_scores: top.kps_scores,
                        pose_roll_deg: roll_deg,
                        detector_id: top.detector_id.clone(),
                        track_id: top.track_id,
                    });
                }
            }
            if fused.len() >= max_faces {
                break;
            }
        }
        fused
    }

    fn refine_face_crop(
        &mut self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        face: &DetectedFace,
        score_thresh: f32,
        iou_thresh: f32,
    ) -> DetectedFace {
        let [x1, y1, x2, y2] = face.bbox;
        let bw = (x2 - x1).max(8.0);
        let bh = (y2 - y1).max(8.0);
        let cx = (x1 + x2) * 0.5;
        let cy = (y1 + y2) * 0.5;
        let half = bw.max(bh) * 1.15;
        let ix1 = ((cx - half).floor().max(0.0) as usize).min(image.width);
        let iy1 = ((cy - half).floor().max(0.0) as usize).min(image.height);
        let ix2 = ((cx + half).ceil() as usize).min(image.width);
        let iy2 = ((cy + half).ceil() as usize).min(image.height);
        if ix2 < ix1 + 32 || iy2 < iy1 + 32 {
            return face.clone();
        }
        let crop = image.crop_roi(ix1, iy1, ix2, iy2);
        let sub_thresh = (score_thresh * 0.72).max(0.20);
        let Ok((sub_faces, _)) = self.run_raw_inference(loaded, &crop, sub_thresh, iou_thresh, 4, None)
        else {
            return face.clone();
        };

        let mut best: Option<DetectedFace> = None;
        let mut best_metric = -1.0f32;
        let fw = image.width as f32;
        let fh = image.height as f32;
        for sf in sub_faces {
            let mapped_box = [
                (sf.bbox[0] + ix1 as f32).clamp(0.0, fw),
                (sf.bbox[1] + iy1 as f32).clamp(0.0, fh),
                (sf.bbox[2] + ix1 as f32).clamp(0.0, fw),
                (sf.bbox[3] + iy1 as f32).clamp(0.0, fh),
            ];
            let iou = bbox_iou(&face.bbox, &mapped_box);
            if iou < 0.40 {
                continue;
            }
            let mut mapped_kps = sf.kps5;
            for k in &mut mapped_kps {
                k[0] += ix1 as f32;
                k[1] += iy1 as f32;
            }
            if !kps_are_geometrically_valid(&mapped_kps, Some(mapped_box)) {
                continue;
            }
            let metric = sf.score * (0.6 + 0.4 * iou);
            if metric > best_metric {
                best_metric = metric;
                let (roll_deg, _, _) = estimate_face_pose_5pt(&mapped_kps);
                best = Some(DetectedFace {
                    bbox: mapped_box,
                    score: face.score.max(sf.score),
                    kps5: mapped_kps,
                    kps68: None,
                    kps_scores: sf.kps_scores,
                    pose_roll_deg: roll_deg,
                    detector_id: face.detector_id.clone(),
                    track_id: face.track_id,
                });
            }
        }
        best.unwrap_or_else(|| face.clone())
    }

    fn detect_roi_hints(
        &mut self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        roi_hints: &[[f32; 4]],
        existing: &[DetectedFace],
        score_thresh: f32,
        iou_thresh: f32,
    ) -> Vec<DetectedFace> {
        let mut recovered = Vec::new();
        let relaxed_thresh = (score_thresh * 0.72).max(0.24);
        let fw = image.width as f32;
        let fh = image.height as f32;

        for hb in roi_hints.iter().take(4) {
            if existing.iter().any(|f| bbox_iou(hb, &f.bbox) >= 0.22) {
                continue;
            }
            let bw = (hb[2] - hb[0]).max(12.0);
            let bh = (hb[3] - hb[1]).max(12.0);
            let cx = (hb[0] + hb[2]) * 0.5;
            let cy = (hb[1] + hb[3]) * 0.5;
            let half = bw.max(bh) * 1.25;
            let ix1 = ((cx - half).floor().max(0.0) as usize).min(image.width);
            let iy1 = ((cy - half).floor().max(0.0) as usize).min(image.height);
            let ix2 = ((cx + half).ceil() as usize).min(image.width);
            let iy2 = ((cy + half).ceil() as usize).min(image.height);
            if ix2 < ix1 + 24 || iy2 < iy1 + 24 {
                continue;
            }
            let crop = image.crop_roi(ix1, iy1, ix2, iy2);
            let mut sub_faces = self
                .run_raw_inference(loaded, &crop, relaxed_thresh, iou_thresh, 4, None)
                .map(|r| r.0)
                .unwrap_or_default();

            if sub_faces.is_empty() {
                for ang in [-28.0f32, 28.0] {
                    let (rot_crop, m_inv) = rotate_image_bound(&crop, ang);
                    if let Ok((rot_faces, _)) =
                        self.run_raw_inference(loaded, &rot_crop, relaxed_thresh, iou_thresh, 2, None)
                    {
                        for rf in rot_faces {
                            if let Some(mf) = map_face_affine(&rf, &m_inv, crop.width, crop.height) {
                                sub_faces.push(mf);
                            }
                        }
                        if !sub_faces.is_empty() {
                            break;
                        }
                    }
                }
            }

            for sf in sub_faces {
                let mapped_box = [
                    (sf.bbox[0] + ix1 as f32).clamp(0.0, fw),
                    (sf.bbox[1] + iy1 as f32).clamp(0.0, fh),
                    (sf.bbox[2] + ix1 as f32).clamp(0.0, fw),
                    (sf.bbox[3] + iy1 as f32).clamp(0.0, fh),
                ];
                if bbox_iou(hb, &mapped_box) < 0.15 {
                    continue;
                }
                let mut mapped_kps = sf.kps5;
                for k in &mut mapped_kps {
                    k[0] += ix1 as f32;
                    k[1] += iy1 as f32;
                }
                if kps_are_geometrically_valid(&mapped_kps, Some(mapped_box)) {
                    let (roll_deg, _, _) = estimate_face_pose_5pt(&mapped_kps);
                    recovered.push(DetectedFace {
                        bbox: mapped_box,
                        score: sf.score,
                        kps5: mapped_kps,
                        kps68: None,
                        kps_scores: sf.kps_scores,
                        pose_roll_deg: roll_deg,
                        detector_id: loaded.model.id.clone(),
                        track_id: None,
                    });
                }
            }
        }
        recovered
    }

    fn detect_multiscale_fallback(
        &mut self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        score_thresh: f32,
        iou_thresh: f32,
        max_faces: usize,
    ) -> Vec<DetectedFace> {
        let mut candidates = Vec::new();
        let max_dim = image.width.max(image.height);
        if Self::has_dynamic_hw(loaded) && max_dim >= 800 {
            if let Ok((hi_faces, _)) = self.run_raw_inference(
                loaded,
                image,
                score_thresh,
                iou_thresh,
                max_faces,
                Some((960, 960)),
            ) {
                candidates.extend(hi_faces);
                if !candidates.is_empty() {
                    return candidates;
                }
            }
        }
        if max_dim >= 600 {
            let ow = image.width;
            let oh = image.height;
            let mut tiles = vec![(
                (ow as f32 * 0.20) as usize,
                (oh as f32 * 0.15) as usize,
                (ow as f32 * 0.80) as usize,
                (oh as f32 * 0.85) as usize,
            )];
            if max_dim >= 900 {
                let mx = ow / 2;
                let my = oh / 2;
                let px = (ow as f32 * 0.08) as usize;
                let py = (oh as f32 * 0.08) as usize;
                tiles.push((0, 0, (mx + px).min(ow), (my + py).min(oh)));
                tiles.push((mx.saturating_sub(px), 0, ow, (my + py).min(oh)));
                tiles.push((0, my.saturating_sub(py), (mx + px).min(ow), oh));
                tiles.push((mx.saturating_sub(px), my.saturating_sub(py), ow, oh));
            }
            for (ix1, iy1, ix2, iy2) in tiles {
                if ix2 <= ix1 + 16 || iy2 <= iy1 + 16 {
                    continue;
                }
                let crop = image.crop_roi(ix1, iy1, ix2, iy2);
                if let Ok((sub_faces, _)) =
                    self.run_raw_inference(loaded, &crop, score_thresh, iou_thresh, max_faces, None)
                {
                    for sf in sub_faces {
                        let mapped_box = [
                            (sf.bbox[0] + ix1 as f32).clamp(0.0, ow as f32),
                            (sf.bbox[1] + iy1 as f32).clamp(0.0, oh as f32),
                            (sf.bbox[2] + ix1 as f32).clamp(0.0, ow as f32),
                            (sf.bbox[3] + iy1 as f32).clamp(0.0, oh as f32),
                        ];
                        let mut kps = sf.kps5;
                        for k in &mut kps {
                            k[0] += ix1 as f32;
                            k[1] += iy1 as f32;
                        }
                        let (roll_deg, _, _) = estimate_face_pose_5pt(&kps);
                        candidates.push(DetectedFace {
                            bbox: mapped_box,
                            score: sf.score,
                            kps5: kps,
                            kps68: None,
                            kps_scores: sf.kps_scores,
                            pose_roll_deg: roll_deg,
                            detector_id: sf.detector_id,
                            track_id: None,
                        });
                    }
                    if candidates.len() >= max_faces {
                        break;
                    }
                }
            }
        }
        candidates
    }

    fn detect_rotated_fallback(
        &mut self,
        loaded: &LoadedSession,
        image: &ImageBgr,
        score_thresh: f32,
        iou_thresh: f32,
        max_faces: usize,
    ) -> Vec<DetectedFace> {
        if image.data.len() < 12 {
            return Vec::new();
        }
        // Skip flat/blank images
        let first = image.data[0];
        if image.data.iter().all(|&b| b == first) {
            return Vec::new();
        }
        for angle_deg in [-32.0f32, 32.0, -90.0, 90.0, 180.0] {
            let (rot_img, m_inv) = rotate_image_bound(image, angle_deg);
            let Ok((rot_faces, _)) =
                self.run_raw_inference(loaded, &rot_img, score_thresh, iou_thresh, max_faces, None)
            else {
                continue;
            };
            if rot_faces.is_empty() {
                continue;
            }
            let mut mapped = Vec::new();
            for rf in rot_faces {
                if let Some(mf) = map_face_affine(&rf, &m_inv, image.width, image.height) {
                    if kps_are_geometrically_valid(&mf.kps5, Some(mf.bbox)) {
                        mapped.push(mf);
                    }
                }
            }
            if !mapped.is_empty() {
                return mapped;
            }
        }
        Vec::new()
    }

    /// Run primary detector + optional fallback detectors (`yoloface_8n`), ROI hints, multi-scale, rotated fallback, and WBF fusion.
    pub fn detect(
        &mut self,
        primary: &LoadedSession,
        fallbacks: &[Arc<LoadedSession>],
        image: &ImageBgr,
        opts: &DetectOptions,
        roi_hints: Option<&[[f32; 4]]>,
    ) -> Result<Vec<DetectedFace>> {
        if image.width == 0 || image.height == 0 {
            return Ok(Vec::new());
        }
        let (mut detections, is_spatial_real) = self.run_raw_inference(
            primary,
            image,
            opts.score_thresh,
            opts.iou_thresh,
            opts.max_faces,
            None,
        )?;

        if let Some(hints) = roi_hints {
            if !hints.is_empty() && is_spatial_real {
                let rec = self.detect_roi_hints(
                    primary,
                    image,
                    hints,
                    &detections,
                    opts.score_thresh,
                    opts.iou_thresh,
                );
                detections.extend(rec);
            }
        }

        if !fallbacks.is_empty() {
            let top_score = detections.iter().map(|f| f.score).fold(0.0f32, f32::max);
            let need_fb =
                detections.is_empty() || top_score < (opts.score_thresh + 0.12).max(0.56);
            if need_fb {
                for fb in fallbacks {
                    if fb.model.id == primary.model.id {
                        continue;
                    }
                    if let Ok((fb_faces, _)) = self.run_raw_inference(
                        fb,
                        image,
                        opts.score_thresh,
                        opts.iou_thresh,
                        opts.max_faces,
                        None,
                    ) {
                        detections.extend(fb_faces);
                    }
                }
            }
        }

        if detections.is_empty() && opts.multi_scale && is_spatial_real {
            detections.extend(self.detect_multiscale_fallback(
                primary,
                image,
                opts.score_thresh,
                opts.iou_thresh,
                opts.max_faces,
            ));
        }

        if detections.is_empty() && opts.retry_rotated {
            let mut rot_faces = self.detect_rotated_fallback(
                primary,
                image,
                opts.score_thresh,
                opts.iou_thresh,
                opts.max_faces,
            );
            if rot_faces.is_empty() {
                for fb in fallbacks {
                    if fb.model.id == primary.model.id {
                        continue;
                    }
                    rot_faces = self.detect_rotated_fallback(
                        fb,
                        image,
                        opts.score_thresh,
                        opts.iou_thresh,
                        opts.max_faces,
                    );
                    if !rot_faces.is_empty() {
                        break;
                    }
                }
            }
            detections.extend(rot_faces);
        }

        if detections.is_empty() {
            return Ok(Vec::new());
        }

        let mut fused = self.fuse_detections(detections, opts.iou_thresh, opts.max_faces);
        if opts.refine_crops && is_spatial_real && image.width.min(image.height) >= 320 {
            for f in &mut fused {
                let bw = f.bbox[2] - f.bbox[0];
                let bh = f.bbox[3] - f.bbox[1];
                let needs_refine = bw.min(bh) < 80.0
                    || f.score < (opts.score_thresh + 0.14).max(0.60)
                    || f.pose_roll_deg.abs() > 18.0;
                if needs_refine {
                    *f = self.refine_face_crop(primary, image, f, opts.score_thresh, opts.iou_thresh);
                }
            }
        }

        fused.sort_by(|a, b| {
            b.area()
                .partial_cmp(&a.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        fused.truncate(opts.max_faces);
        Ok(fused)
    }
}
