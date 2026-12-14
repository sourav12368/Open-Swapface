use std::collections::HashMap;
use std::f32::consts::PI;

use nalgebra::{Matrix2, Vector2};
use rayon::prelude::*;

use crate::error::{Result, SwapError};
use crate::schemas::{BlendMode, ColorTransferMode};

/// Contiguous row-major `HxWx3` BGR `u8` image buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageBgr {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl ImageBgr {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| SwapError::ImageProc("Image dimensions overflow".into()))?;
        if data.len() != expected {
            return Err(SwapError::ImageProc(format!(
                "ImageBgr buffer len {} != expected {} ({width}x{height}x3)",
                data.len(),
                expected
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; width * height * 3],
        }
    }

    pub fn filled(width: usize, height: usize, bgr: [u8; 3]) -> Self {
        let mut data = vec![0u8; width * height * 3];
        for px in data.chunks_exact_mut(3) {
            px[0] = bgr[0];
            px[1] = bgr[1];
            px[2] = bgr[2];
        }
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, bgr: [u8; 3]) {
        let idx = (y * self.width + x) * 3;
        self.data[idx] = bgr[0];
        self.data[idx + 1] = bgr[1];
        self.data[idx + 2] = bgr[2];
    }

    pub fn to_f32(&self) -> ImageF32 {
        let data = self.data.par_iter().map(|&v| v as f32).collect();
        ImageF32 {
            width: self.width,
            height: self.height,
            channels: 3,
            data,
        }
    }

    /// Extract a clipped ROI `[x1..x2, y1..y2]` into a new `ImageBgr`.
    pub fn crop_roi(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> ImageBgr {
        let x1 = x1.min(self.width);
        let x2 = x2.min(self.width);
        let y1 = y1.min(self.height);
        let y2 = y2.min(self.height);
        if x2 <= x1 || y2 <= y1 {
            return ImageBgr::zeros(0, 0);
        }
        let rw = x2 - x1;
        let rh = y2 - y1;
        let mut out = vec![0u8; rw * rh * 3];
        let src_stride = self.width * 3;
        let dst_stride = rw * 3;
        for row in 0..rh {
            let s_off = (y1 + row) * src_stride + x1 * 3;
            let d_off = row * dst_stride;
            out[d_off..d_off + dst_stride].copy_from_slice(&self.data[s_off..s_off + dst_stride]);
        }
        ImageBgr {
            width: rw,
            height: rh,
            data: out,
        }
    }

    /// Blit `roi` into `self` at `(x1, y1)`.
    pub fn blit_roi(&mut self, x1: usize, y1: usize, roi: &ImageBgr) {
        if x1 >= self.width || y1 >= self.height || roi.width == 0 || roi.height == 0 {
            return;
        }
        let cw = roi.width.min(self.width - x1);
        let ch = roi.height.min(self.height - y1);
        let dst_stride = self.width * 3;
        let src_stride = roi.width * 3;
        let copy_bytes = cw * 3;
        for row in 0..ch {
            let d_off = (y1 + row) * dst_stride + x1 * 3;
            let s_off = row * src_stride;
            self.data[d_off..d_off + copy_bytes]
                .copy_from_slice(&roi.data[s_off..s_off + copy_bytes]);
        }
    }

    /// Decode an image file (PNG/JPEG/WebP/BMP) into BGR `u8` buffer.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let dyn_img = image::open(path)
            .map_err(|e| SwapError::ImageProc(format!("Failed to decode {}: {e}", path.display())))?;
        let rgb = dyn_img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let raw = rgb.into_raw();
        let mut bgr = vec![0u8; raw.len()];
        for (dst, src) in bgr.chunks_exact_mut(3).zip(raw.chunks_exact(3)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        Ok(Self {
            width: w,
            height: h,
            data: bgr,
        })
    }

    /// Save BGR image to disk as PNG.
    pub fn save_png(&self, path: &std::path::Path) -> Result<()> {
        let mut rgb = vec![0u8; self.data.len()];
        for (dst, src) in rgb.chunks_exact_mut(3).zip(self.data.chunks_exact(3)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        let buf: image::ImageBuffer<image::Rgb<u8>, Vec<u8>> =
            image::ImageBuffer::from_raw(self.width as u32, self.height as u32, rgb)
                .ok_or_else(|| SwapError::ImageProc("Invalid dimensions for PNG save".into()))?;
        buf.save(path)
            .map_err(|e| SwapError::ImageProc(format!("Failed to save {}: {e}", path.display())))
    }
}

/// Contiguous row-major `HxWxC` `f32` image buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageF32 {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

impl ImageF32 {
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<f32>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| SwapError::ImageProc("ImageF32 dimensions overflow".into()))?;
        if data.len() != expected {
            return Err(SwapError::ImageProc(format!(
                "ImageF32 buffer len {} != expected {} ({width}x{height}x{channels})",
                data.len(),
                expected
            )));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    pub fn zeros(width: usize, height: usize, channels: usize) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![0.0f32; width * height * channels],
        }
    }

    pub fn filled(width: usize, height: usize, channels: usize, val: f32) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![val; width * height * channels],
        }
    }

    pub fn to_bgr_u8(&self) -> ImageBgr {
        debug_assert_eq!(self.channels, 3);
        let data = self
            .data
            .par_iter()
            .map(|&v| (v + 0.5).clamp(0.0, 255.0) as u8)
            .collect();
        ImageBgr {
            width: self.width,
            height: self.height,
            data,
        }
    }
}

/// Contiguous row-major `HxW` `f32` single-channel mask buffer (typically `[0.0, 1.0]`).
#[derive(Clone, Debug, PartialEq)]
pub struct MaskF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl MaskF32 {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| SwapError::ImageProc("MaskF32 dimensions overflow".into()))?;
        if data.len() != expected {
            return Err(SwapError::ImageProc(format!(
                "MaskF32 buffer len {} != expected {} ({width}x{height})",
                data.len(),
                expected
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0f32; width * height],
        }
    }

    pub fn filled(width: usize, height: usize, val: f32) -> Self {
        Self {
            width,
            height,
            data: vec![val; width * height],
        }
    }

    pub fn clamp_01(&mut self) {
        for v in &mut self.data {
            *v = v.clamp(0.0, 1.0);
        }
    }

    pub fn zero_border(&mut self, border: usize) {
        if self.width == 0 || self.height == 0 || border == 0 {
            return;
        }
        let b = border.min(self.width / 2).min(self.height / 2);
        for y in 0..self.height {
            let row = &mut self.data[y * self.width..(y + 1) * self.width];
            if y < b || y >= self.height - b {
                row.fill(0.0);
            } else {
                row[..b].fill(0.0);
                row[self.width - b..].fill(0.0);
            }
        }
    }

    pub fn to_image_f32(&self) -> ImageF32 {
        ImageF32 {
            width: self.width,
            height: self.height,
            channels: 1,
            data: self.data.clone(),
        }
    }

    pub fn from_image_f32(img: ImageF32) -> Self {
        debug_assert_eq!(img.channels, 1);
        Self {
            width: img.width,
            height: img.height,
            data: img.data,
        }
    }
}

/// Reusable scratch buffers to minimize per-frame heap allocations.
#[derive(Default, Debug)]
pub struct ScratchBuffers {
    pub f32_tmp_a: Vec<f32>,
    pub f32_tmp_b: Vec<f32>,
    pub u8_tmp: Vec<u8>,
}

impl ScratchBuffers {
    pub fn ensure_f32_a(&mut self, len: usize) -> &mut [f32] {
        if self.f32_tmp_a.len() < len {
            self.f32_tmp_a.resize(len, 0.0);
        }
        &mut self.f32_tmp_a[..len]
    }

    pub fn ensure_f32_b(&mut self, len: usize) -> &mut [f32] {
        if self.f32_tmp_b.len() < len {
            self.f32_tmp_b.resize(len, 0.0);
        }
        &mut self.f32_tmp_b[..len]
    }
}

// ---------------------------------------------------------------------------
// Landmark templates, pose estimation & 2D Affine / Umeyama Similarity
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignTemplate {
    Arcface,
    Ffhq512,
    Arcface512,
}

pub const ARCFACE_DST_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

pub const FFHQ_512_TEMPLATE: [[f32; 2]; 5] = [
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
];

pub const ARCFACE_512_TEMPLATE: [[f32; 2]; 5] = [
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
];

pub fn get_reference_landmarks(image_size: usize, template: AlignTemplate) -> [[f32; 2]; 5] {
    let sz = image_size as f32;
    match template {
        AlignTemplate::Ffhq512 => FFHQ_512_TEMPLATE.map(|[x, y]| [x * sz, y * sz]),
        AlignTemplate::Arcface512 => ARCFACE_512_TEMPLATE.map(|[x, y]| [x * sz, y * sz]),
        AlignTemplate::Arcface => {
            let (ratio, diff_x) = if image_size % 112 == 0 {
                (sz / 112.0, 0.0)
            } else {
                let r = sz / 128.0;
                (r, 8.0 * r)
            };
            ARCFACE_DST_112.map(|[x, y]| [x * ratio + diff_x, y * ratio])
        }
    }
}

/// 2x3 row-major 2D affine matrix `[[a, b, tx], [c, d, ty]]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2x3 {
    pub m: [[f32; 3]; 2],
}

impl Affine2x3 {
    pub const fn identity() -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        }
    }

    pub fn from_rows(r0: [f32; 3], r1: [f32; 3]) -> Self {
        Self { m: [r0, r1] }
    }

    #[inline]
    pub fn transform_point(&self, pt: [f32; 2]) -> [f32; 2] {
        [
            self.m[0][0] * pt[0] + self.m[0][1] * pt[1] + self.m[0][2],
            self.m[1][0] * pt[0] + self.m[1][1] * pt[1] + self.m[1][2],
        ]
    }

    pub fn transform_points(&self, pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
        pts.iter().map(|&p| self.transform_point(p)).collect()
    }

    /// Compose `self * rhs` (`x -> self(rhs(x))`).
    pub fn compose(&self, rhs: &Affine2x3) -> Affine2x3 {
        let a = &self.m;
        let b = &rhs.m;
        Affine2x3 {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    pub fn invert(&self) -> Option<Affine2x3> {
        let a = self.m[0][0] as f64;
        let b = self.m[0][1] as f64;
        let tx = self.m[0][2] as f64;
        let c = self.m[1][0] as f64;
        let d = self.m[1][1] as f64;
        let ty = self.m[1][2] as f64;

        let det = a * d - b * c;
        if det.abs() <= 1e-12 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;
        Some(Affine2x3 {
            m: [
                [
                    (d * inv_det) as f32,
                    (-b * inv_det) as f32,
                    ((b * ty - d * tx) * inv_det) as f32,
                ],
                [
                    (-c * inv_det) as f32,
                    (a * inv_det) as f32,
                    ((c * tx - a * ty) * inv_det) as f32,
                ],
            ],
        })
    }

    pub fn scale(&self) -> f32 {
        self.m[0][0].hypot(self.m[1][0])
    }
}

/// Closed-form weighted Umeyama 2D similarity transform (`rotation + uniform scale + translation`)
/// using `nalgebra` 2x2 SVD.
pub fn weighted_umeyama_2d(
    src: &[[f32; 2]],
    dst: &[[f32; 2]],
    weights: Option<&[f32]>,
) -> Option<Affine2x3> {
    if src.len() < 2 || src.len() != dst.len() {
        return None;
    }
    let n = src.len();
    for i in 0..n {
        if !(src[i][0].is_finite()
            && src[i][1].is_finite()
            && dst[i][0].is_finite()
            && dst[i][1].is_finite())
        {
            return None;
        }
    }

    let mut w = Vec::with_capacity(n);
    if let Some(ws) = weights {
        if ws.len() == n {
            for &v in ws {
                w.push((v as f64).clamp(0.05, 10.0));
            }
        } else {
            w.resize(n, 1.0);
        }
    } else {
        w.resize(n, 1.0);
    }

    let w_sum: f64 = w.iter().sum();
    if w_sum <= 1e-8 || !w_sum.is_finite() {
        return None;
    }
    for wi in &mut w {
        *wi /= w_sum;
    }

    let mut mu_s = Vector2::zeros();
    let mut mu_d = Vector2::zeros();
    for i in 0..n {
        mu_s += Vector2::new(src[i][0] as f64, src[i][1] as f64) * w[i];
        mu_d += Vector2::new(dst[i][0] as f64, dst[i][1] as f64) * w[i];
    }

    let mut var_s = 0.0f64;
    let mut cov = Matrix2::zeros();
    for i in 0..n {
        let ds = Vector2::new(src[i][0] as f64, src[i][1] as f64) - mu_s;
        let dd = Vector2::new(dst[i][0] as f64, dst[i][1] as f64) - mu_d;
        var_s += w[i] * ds.norm_squared();
        cov += (dd * w[i]) * ds.transpose();
    }
    if var_s <= 1e-6 || !var_s.is_finite() {
        return None;
    }

    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let s = svd.singular_values;

    let mut d = Vector2::new(1.0, 1.0);
    if u.determinant() * v_t.determinant() < 0.0 {
        d[1] = -1.0;
    }
    let rot = u * Matrix2::from_diagonal(&d) * v_t;
    let scale = (s[0] * d[0] + s[1] * d[1]) / var_s;
    if !scale.is_finite() || scale <= 1e-6 {
        return None;
    }
    let trans = mu_d - scale * (rot * mu_s);

    let m = [
        [
            (scale * rot[(0, 0)]) as f32,
            (scale * rot[(0, 1)]) as f32,
            trans[0] as f32,
        ],
        [
            (scale * rot[(1, 0)]) as f32,
            (scale * rot[(1, 1)]) as f32,
            trans[1] as f32,
        ],
    ];
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    Some(Affine2x3 { m })
}

/// Least-squares 2D full affine fit (`src -> dst`) using `nalgebra` 3x3 linear solve.
pub fn estimate_affine_2d(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Option<Affine2x3> {
    if src.len() < 3 || src.len() != dst.len() {
        return None;
    }
    let mut ata = nalgebra::Matrix3::<f64>::zeros();
    let mut atbx = nalgebra::Vector3::<f64>::zeros();
    let mut atby = nalgebra::Vector3::<f64>::zeros();

    for (&s, &d) in src.iter().zip(dst.iter()) {
        let x = nalgebra::Vector3::new(s[0] as f64, s[1] as f64, 1.0);
        ata += x * x.transpose();
        atbx += x * (d[0] as f64);
        atby += x * (d[1] as f64);
    }
    let decomp = ata.lu();
    let px = decomp.solve(&atbx)?;
    let py = decomp.solve(&atby)?;
    let out = Affine2x3::from_rows(
        [px[0] as f32, px[1] as f32, px[2] as f32],
        [py[0] as f32, py[1] as f32, py[2] as f32],
    );
    if out.m.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    Some(out)
}

/// Build 2D rotation matrix (OpenCV `cv2.getRotationMatrix2D` convention, counter-clockwise in Y-down?
/// Wait: OpenCV `getRotationMatrix2D((cx,cy), angle_deg, scale)` uses `alpha = scale*cos(angle)`, `beta = scale*sin(angle)`
/// with `[[alpha, beta, (1-alpha)*cx - beta*cy], [-beta, alpha, beta*cx + (1-alpha)*cy]]`).
pub fn rotation_matrix_2d(center: [f32; 2], angle_deg: f32, scale: f32) -> Affine2x3 {
    let rad = angle_deg * (PI / 180.0);
    let alpha = scale * rad.cos();
    let beta = scale * rad.sin();
    Affine2x3::from_rows(
        [
            alpha,
            beta,
            (1.0 - alpha) * center[0] - beta * center[1],
        ],
        [
            -beta,
            alpha,
            beta * center[0] + (1.0 - alpha) * center[1],
        ],
    )
}

/// Estimate `(roll_deg, yaw_proxy, pitch_proxy)` from 5-pt facial landmarks.
pub fn estimate_face_pose_5pt(kps5: &[[f32; 2]; 5]) -> (f32, f32, f32) {
    let [le, re, nose, lm, rm] = *kps5;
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
    let yaw_proxy = (nose_x.abs() * 2.0).clamp(0.0, 1.5);

    let em_dx = mouth_mid[0] - eye_mid[0];
    let em_dy = mouth_mid[1] - eye_mid[1];
    let em_dist = (em_dx * uy[0] + em_dy * uy[1]).max(1e-3);
    let nose_y = (nose_dx * uy[0] + nose_dy * uy[1]) / em_dist;
    let pitch_proxy = ((nose_y - 0.52) * 2.0).clamp(-1.5, 1.5);

    (roll_deg, yaw_proxy, pitch_proxy)
}

pub fn kps_are_geometrically_valid(kps5: &[[f32; 2]; 5], bbox: Option<[f32; 4]>) -> bool {
    if kps5.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return false;
    }
    let [le, re, nose, lm, rm] = *kps5;
    let eye_vec = [re[0] - le[0], re[1] - le[1]];
    let eye_dist = eye_vec[0].hypot(eye_vec[1]);
    if eye_dist < 3.0 {
        return false;
    }
    let ux = [eye_vec[0] / eye_dist, eye_vec[1] / eye_dist];
    let uy = [-ux[1], ux[0]];
    let eye_mid = [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5];
    let mouth_mid = [(lm[0] + rm[0]) * 0.5, (lm[1] + rm[1]) * 0.5];

    let mouth_y = (mouth_mid[0] - eye_mid[0]) * uy[0] + (mouth_mid[1] - eye_mid[1]) * uy[1];
    if mouth_y <= eye_dist * 0.20 {
        return false;
    }
    let nose_y = (nose[0] - eye_mid[0]) * uy[0] + (nose[1] - eye_mid[1]) * uy[1];
    if nose_y < -eye_dist * 0.10 || nose_y > mouth_y + eye_dist * 0.35 {
        return false;
    }

    if let Some([x1, y1, x2, y2]) = bbox {
        let bw = (x2 - x1).max(1.0);
        let bh = (y2 - y1).max(1.0);
        let diag = bw.hypot(bh);
        if eye_dist > diag * 0.95 {
            return false;
        }
        let cx = (x1 + x2) * 0.5;
        let cy = (y1 + y2) * 0.5;
        let mean_x = kps5.iter().map(|p| p[0]).sum::<f32>() / 5.0;
        let mean_y = kps5.iter().map(|p| p[1]).sum::<f32>() / 5.0;
        if (mean_x - cx).hypot(mean_y - cy) > diag * 0.65 {
            return false;
        }
    }
    true
}

pub fn align_face(
    image: &ImageBgr,
    kps5: &[[f32; 2]; 5],
    image_size: usize,
    template: AlignTemplate,
    point_weights: Option<[f32; 5]>,
) -> (ImageBgr, Affine2x3) {
    let dst = get_reference_landmarks(image_size, template);
    let base_w = [1.20f32, 1.20, 1.00, 0.80, 0.80];
    let eff_w = match point_weights {
        Some(pw) => [
            base_w[0] * pw[0].clamp(0.15, 1.0),
            base_w[1] * pw[1].clamp(0.15, 1.0),
            base_w[2] * pw[2].clamp(0.15, 1.0),
            base_w[3] * pw[3].clamp(0.15, 1.0),
            base_w[4] * pw[4].clamp(0.15, 1.0),
        ],
        None => base_w,
    };

    let matrix = weighted_umeyama_2d(kps5, &dst, Some(&eff_w)).unwrap_or_else(|| {
        let min_x = kps5.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let max_x = kps5.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = kps5.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_y = kps5.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let scale_span = if template == AlignTemplate::Ffhq512 {
            2.8
        } else {
            2.2
        };
        let span = ((max_x - min_x).max(max_y - min_y) * scale_span).max(16.0);
        let s = image_size as f32 / span;
        let half = image_size as f32 * 0.5;
        Affine2x3::from_rows([s, 0.0, half - cx * s], [0.0, s, half - cy * s])
    });

    let warp_scale = matrix.scale();
    let interp = if warp_scale > 1.35 {
        Interpolation::Cubic
    } else {
        Interpolation::Linear
    };
    let aligned = warp_affine_bgr(
        image,
        &matrix,
        image_size,
        image_size,
        interp,
        BorderMode::Reflect101,
    );
    (aligned, matrix)
}

// ---------------------------------------------------------------------------
// Interpolation, Border Handling, Resize, Warp Affine & Remap
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BorderMode {
    Constant(f32),
    Replicate,
    Reflect101,
}

#[inline]
fn border_index(idx: isize, len: usize, mode: BorderMode) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if idx >= 0 && (idx as usize) < len {
        return Some(idx as usize);
    }
    match mode {
        BorderMode::Constant(_) => None,
        BorderMode::Replicate => Some(idx.clamp(0, (len - 1) as isize) as usize),
        BorderMode::Reflect101 => {
            if len == 1 {
                return Some(0);
            }
            let period = (2 * (len - 1)) as isize;
            let mut m = idx.rem_euclid(period);
            if m >= len as isize {
                m = period - m;
            }
            Some(m as usize)
        }
    }
}

#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    // Catmull-Rom / Keys bicubic (a = -0.75, matching OpenCV INTER_CUBIC)
    let a = -0.75f32;
    let w0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a;
    let w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let t2 = 1.0 - t;
    let w2 = ((a + 2.0) * t2 - (a + 3.0)) * t2 * t2 + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

#[inline]
fn sample_bgr_linear(src: &ImageBgr, sx: f32, sy: f32, border: BorderMode) -> [f32; 3] {
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let const_val = match border {
        BorderMode::Constant(v) => v.clamp(0.0, 255.0),
        _ => 0.0,
    };

    let fetch = |x: isize, y: isize| -> [f32; 3] {
        match (
            border_index(x, src.width, border),
            border_index(y, src.height, border),
        ) {
            (Some(ix), Some(iy)) => {
                let idx = (iy * src.width + ix) * 3;
                [
                    src.data[idx] as f32,
                    src.data[idx + 1] as f32,
                    src.data[idx + 2] as f32,
                ]
            }
            _ => [const_val, const_val, const_val],
        }
    };

    let p00 = fetch(x0, y0);
    let p10 = fetch(x0 + 1, y0);
    let p01 = fetch(x0, y0 + 1);
    let p11 = fetch(x0 + 1, y0 + 1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ]
}

#[inline]
fn sample_bgr_cubic(src: &ImageBgr, sx: f32, sy: f32, border: BorderMode) -> [f32; 3] {
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let wx = cubic_weights(fx);
    let wy = cubic_weights(fy);
    let const_val = match border {
        BorderMode::Constant(v) => v.clamp(0.0, 255.0),
        _ => 0.0,
    };

    let mut acc = [0.0f32; 3];
    for j in 0..4 {
        let yy = border_index(y0 + (j as isize) - 1, src.height, border);
        let mut row_acc = [0.0f32; 3];
        for i in 0..4 {
            let xx = border_index(x0 + (i as isize) - 1, src.width, border);
            let px = match (xx, yy) {
                (Some(ix), Some(iy)) => {
                    let idx = (iy * src.width + ix) * 3;
                    [
                        src.data[idx] as f32,
                        src.data[idx + 1] as f32,
                        src.data[idx + 2] as f32,
                    ]
                }
                _ => [const_val, const_val, const_val],
            };
            row_acc[0] += px[0] * wx[i];
            row_acc[1] += px[1] * wx[i];
            row_acc[2] += px[2] * wx[i];
        }
        acc[0] += row_acc[0] * wy[j];
        acc[1] += row_acc[1] * wy[j];
        acc[2] += row_acc[2] * wy[j];
    }
    [
        acc[0].clamp(0.0, 255.0),
        acc[1].clamp(0.0, 255.0),
        acc[2].clamp(0.0, 255.0),
    ]
}

#[inline]
fn sample_f32_linear_ch<const C: usize>(
    src: &[f32],
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    border: BorderMode,
) -> [f32; C] {
    let x0 = sx.floor() as isize;
    let y0 = sy.floor() as isize;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let const_val = match border {
        BorderMode::Constant(v) => v,
        _ => 0.0,
    };

    let fetch = |x: isize, y: isize| -> [f32; C] {
        let mut out = [const_val; C];
        if let (Some(ix), Some(iy)) = (border_index(x, w, border), border_index(y, h, border)) {
            let idx = (iy * w + ix) * C;
            out.copy_from_slice(&src[idx..idx + C]);
        }
        out
    };

    let p00 = fetch(x0, y0);
    let p10 = fetch(x0 + 1, y0);
    let p01 = fetch(x0, y0 + 1);
    let p11 = fetch(x0 + 1, y0 + 1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let mut out = [0.0f32; C];
    for c in 0..C {
        out[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
    }
    out
}

/// Resize BGR image with `rayon` row-parallel bilinear/bicubic sampling.
pub fn resize_bgr(
    src: &ImageBgr,
    dst_w: usize,
    dst_h: usize,
    interp: Interpolation,
) -> ImageBgr {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(dst_w, dst_h);
    }
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let row_bytes = dst_w * 3;
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(dy, row)| {
            let sy = (dy as f32 + 0.5) * scale_y - 0.5;
            for dx in 0..dst_w {
                let sx = (dx as f32 + 0.5) * scale_x - 0.5;
                let px = match interp {
                    Interpolation::Nearest => {
                        let ix = border_index(sx.round() as isize, src.width, BorderMode::Replicate)
                            .unwrap_or(0);
                        let iy = border_index(sy.round() as isize, src.height, BorderMode::Replicate)
                            .unwrap_or(0);
                        let p = src.pixel(ix, iy);
                        [p[0] as f32, p[1] as f32, p[2] as f32]
                    }
                    Interpolation::Linear => sample_bgr_linear(src, sx, sy, BorderMode::Replicate),
                    Interpolation::Cubic => sample_bgr_cubic(src, sx, sy, BorderMode::Replicate),
                };
                let o = dx * 3;
                row[o] = (px[0] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 1] = (px[1] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 2] = (px[2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

pub fn resize_mask(src: &MaskF32, dst_w: usize, dst_h: usize) -> MaskF32 {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return MaskF32::zeros(dst_w, dst_h);
    }
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_mut(dst_w).enumerate().for_each(|(dy, row)| {
        let sy = (dy as f32 + 0.5) * scale_y - 0.5;
        for dx in 0..dst_w {
            let sx = (dx as f32 + 0.5) * scale_x - 0.5;
            row[dx] = sample_f32_linear_ch::<1>(
                &src.data,
                src.width,
                src.height,
                sx,
                sy,
                BorderMode::Replicate,
            )[0];
        }
    });
    MaskF32 {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

pub fn resize_f32(src: &ImageF32, dst_w: usize, dst_h: usize) -> ImageF32 {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageF32::zeros(dst_w, dst_h, src.channels);
    }
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let ch = src.channels;
    let scale_x = src.width as f32 / dst_w as f32;
    let scale_y = src.height as f32 / dst_h as f32;
    let mut out = vec![0.0f32; dst_w * dst_h * ch];
    let row_len = dst_w * ch;
    out.par_chunks_mut(row_len).enumerate().for_each(|(dy, row)| {
        let sy = (dy as f32 + 0.5) * scale_y - 0.5;
        let y0 = sy.floor() as isize;
        let fy = sy - y0 as f32;
        let iy0 = border_index(y0, src.height, BorderMode::Replicate).unwrap_or(0);
        let iy1 = border_index(y0 + 1, src.height, BorderMode::Replicate).unwrap_or(0);
        for dx in 0..dst_w {
            let sx = (dx as f32 + 0.5) * scale_x - 0.5;
            let x0 = sx.floor() as isize;
            let fx = sx - x0 as f32;
            let ix0 = border_index(x0, src.width, BorderMode::Replicate).unwrap_or(0);
            let ix1 = border_index(x0 + 1, src.width, BorderMode::Replicate).unwrap_or(0);

            let i00 = (iy0 * src.width + ix0) * ch;
            let i10 = (iy0 * src.width + ix1) * ch;
            let i01 = (iy1 * src.width + ix0) * ch;
            let i11 = (iy1 * src.width + ix1) * ch;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let d_off = dx * ch;
            for c in 0..ch {
                row[d_off + c] = src.data[i00 + c] * w00
                    + src.data[i10 + c] * w10
                    + src.data[i01 + c] * w01
                    + src.data[i11 + c] * w11;
            }
        }
    });
    ImageF32 {
        width: dst_w,
        height: dst_h,
        channels: ch,
        data: out,
    }
}

/// Warp `src` via forward affine matrix `forward_m` (`src -> dst`, matching `cv2.warpAffine`)
/// into a `(dst_w, dst_h)` image.
pub fn warp_affine_bgr(
    src: &ImageBgr,
    forward_m: &Affine2x3,
    dst_w: usize,
    dst_h: usize,
    interp: Interpolation,
    border: BorderMode,
) -> ImageBgr {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(dst_w, dst_h);
    }
    let Some(inv) = forward_m.invert() else {
        return ImageBgr::zeros(dst_w, dst_h);
    };
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let row_bytes = dst_w * 3;
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(dy, row)| {
            let y = dy as f32;
            for dx in 0..dst_w {
                let x = dx as f32;
                let sx = inv.m[0][0] * x + inv.m[0][1] * y + inv.m[0][2];
                let sy = inv.m[1][0] * x + inv.m[1][1] * y + inv.m[1][2];
                let px = match interp {
                    Interpolation::Nearest => {
                        let const_val = match border {
                            BorderMode::Constant(v) => v.clamp(0.0, 255.0),
                            _ => 0.0,
                        };
                        match (
                            border_index(sx.round() as isize, src.width, border),
                            border_index(sy.round() as isize, src.height, border),
                        ) {
                            (Some(ix), Some(iy)) => {
                                let p = src.pixel(ix, iy);
                                [p[0] as f32, p[1] as f32, p[2] as f32]
                            }
                            _ => [const_val, const_val, const_val],
                        }
                    }
                    Interpolation::Linear => sample_bgr_linear(src, sx, sy, border),
                    Interpolation::Cubic => sample_bgr_cubic(src, sx, sy, border),
                };
                let o = dx * 3;
                row[o] = (px[0] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 1] = (px[1] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 2] = (px[2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Warp single-channel `MaskF32` via forward affine matrix `forward_m` (`src -> dst`, `cv2.warpAffine` semantics).
pub fn warp_affine_mask(
    src: &MaskF32,
    forward_m: &Affine2x3,
    dst_w: usize,
    dst_h: usize,
    border: BorderMode,
) -> MaskF32 {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return MaskF32::zeros(dst_w, dst_h);
    }
    let Some(inv) = forward_m.invert() else {
        return MaskF32::zeros(dst_w, dst_h);
    };
    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_mut(dst_w).enumerate().for_each(|(dy, row)| {
        let y = dy as f32;
        for dx in 0..dst_w {
            let x = dx as f32;
            let sx = inv.m[0][0] * x + inv.m[0][1] * y + inv.m[0][2];
            let sy = inv.m[1][0] * x + inv.m[1][1] * y + inv.m[1][2];
            row[dx] = sample_f32_linear_ch::<1>(&src.data, src.width, src.height, sx, sy, border)[0];
        }
    });
    MaskF32 {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Warp 3-channel `ImageF32` via forward affine matrix `forward_m`.
pub fn warp_affine_f32(
    src: &ImageF32,
    forward_m: &Affine2x3,
    dst_w: usize,
    dst_h: usize,
    border: BorderMode,
) -> ImageF32 {
    debug_assert_eq!(src.channels, 3);
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageF32::zeros(dst_w, dst_h, 3);
    }
    let Some(inv) = forward_m.invert() else {
        return ImageF32::zeros(dst_w, dst_h, 3);
    };
    let mut out = vec![0.0f32; dst_w * dst_h * 3];
    let row_len = dst_w * 3;
    out.par_chunks_mut(row_len).enumerate().for_each(|(dy, row)| {
        let y = dy as f32;
        for dx in 0..dst_w {
            let x = dx as f32;
            let sx = inv.m[0][0] * x + inv.m[0][1] * y + inv.m[0][2];
            let sy = inv.m[1][0] * x + inv.m[1][1] * y + inv.m[1][2];
            let px = sample_f32_linear_ch::<3>(&src.data, src.width, src.height, sx, sy, border);
            let o = dx * 3;
            row[o] = px[0];
            row[o + 1] = px[1];
            row[o + 2] = px[2];
        }
    });
    ImageF32 {
        width: dst_w,
        height: dst_h,
        channels: 3,
        data: out,
    }
}

/// Remap `ImageBgr` using dense `(map_x, map_y)` grids (for TPS/RBF mesh warps & beauty reshaping).
pub fn remap_bgr(
    src: &ImageBgr,
    map_x: &[f32],
    map_y: &[f32],
    dst_w: usize,
    dst_h: usize,
    border: BorderMode,
) -> ImageBgr {
    debug_assert_eq!(map_x.len(), dst_w * dst_h);
    debug_assert_eq!(map_y.len(), dst_w * dst_h);
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(dst_w, dst_h);
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let row_bytes = dst_w * 3;
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(dy, row)| {
            let m_off = dy * dst_w;
            for dx in 0..dst_w {
                let sx = map_x[m_off + dx];
                let sy = map_y[m_off + dx];
                let px = sample_bgr_linear(src, sx, sy, border);
                let o = dx * 3;
                row[o] = (px[0] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 1] = (px[1] + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 2] = (px[2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Remap single-channel `MaskF32` using dense `(map_x, map_y)` grids.
pub fn remap_f32_mask(
    src: &MaskF32,
    map_x: &[f32],
    map_y: &[f32],
    dst_w: usize,
    dst_h: usize,
    border: BorderMode,
) -> MaskF32 {
    debug_assert_eq!(map_x.len(), dst_w * dst_h);
    debug_assert_eq!(map_y.len(), dst_w * dst_h);
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return MaskF32::zeros(dst_w, dst_h);
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_mut(dst_w).enumerate().for_each(|(dy, row)| {
        let m_off = dy * dst_w;
        for dx in 0..dst_w {
            let sx = map_x[m_off + dx];
            let sy = map_y[m_off + dx];
            row[dx] = sample_f32_linear_ch::<1>(&src.data, src.width, src.height, sx, sy, border)[0];
        }
    });
    MaskF32 {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Remap 3-channel `ImageF32` using dense `(map_x, map_y)` grids.
pub fn remap_f32(
    src: &ImageF32,
    map_x: &[f32],
    map_y: &[f32],
    dst_w: usize,
    dst_h: usize,
    border: BorderMode,
) -> ImageF32 {
    debug_assert_eq!(src.channels, 3);
    debug_assert_eq!(map_x.len(), dst_w * dst_h);
    debug_assert_eq!(map_y.len(), dst_w * dst_h);
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return ImageF32::zeros(dst_w, dst_h, 3);
    }
    let mut out = vec![0.0f32; dst_w * dst_h * 3];
    let row_len = dst_w * 3;
    out.par_chunks_mut(row_len).enumerate().for_each(|(dy, row)| {
        let m_off = dy * dst_w;
        for dx in 0..dst_w {
            let sx = map_x[m_off + dx];
            let sy = map_y[m_off + dx];
            let px = sample_f32_linear_ch::<3>(&src.data, src.width, src.height, sx, sy, border);
            let o = dx * 3;
            row[o] = px[0];
            row[o + 1] = px[1];
            row[o + 2] = px[2];
        }
    });
    ImageF32 {
        width: dst_w,
        height: dst_h,
        channels: 3,
        data: out,
    }
}

// ---------------------------------------------------------------------------
// Separable Gaussian Blur, Box Blur, Morphology, Drawing & Sobel
// ---------------------------------------------------------------------------

fn gaussian_kernel_1d(ksize: usize, sigma: f32) -> Vec<f32> {
    let k = (ksize | 1).max(1);
    let eff_sigma = if sigma <= 0.0 {
        0.3 * (((k - 1) as f32 * 0.5) - 1.0) + 0.8
    } else {
        sigma
    }
    .max(0.1);
    let half = (k / 2) as isize;
    let denom = 2.0 * eff_sigma * eff_sigma;
    let mut kernel = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for i in -half..=half {
        let v = (-(i * i) as f32 / denom).exp();
        kernel.push(v);
        sum += v;
    }
    if sum > 0.0 {
        for v in &mut kernel {
            *v /= sum;
        }
    }
    kernel
}

fn convolve_1d_separable(
    src: &[f32],
    w: usize,
    h: usize,
    channels: usize,
    kx: &[f32],
    ky: &[f32],
) -> Vec<f32> {
    if w == 0 || h == 0 || channels == 0 {
        return Vec::new();
    }
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let row_len = w * channels;

    let mut horiz = vec![0.0f32; h * row_len];
    horiz.par_chunks_mut(row_len).enumerate().for_each(|(y, dst_row)| {
        let src_row = &src[y * row_len..(y + 1) * row_len];
        for x in 0..w {
            for c in 0..channels {
                let mut acc = 0.0f32;
                for (ki, &kv) in kx.iter().enumerate() {
                    let ix = border_index(x as isize + ki as isize - rx, w, BorderMode::Reflect101)
                        .unwrap_or(0);
                    acc += src_row[ix * channels + c] * kv;
                }
                dst_row[x * channels + c] = acc;
            }
        }
    });

    let mut out = vec![0.0f32; h * row_len];
    out.par_chunks_mut(row_len).enumerate().for_each(|(y, dst_row)| {
        for (kj, &kv) in ky.iter().enumerate() {
            let iy = border_index(y as isize + kj as isize - ry, h, BorderMode::Reflect101)
                .unwrap_or(0);
            let s_row = &horiz[iy * row_len..(iy + 1) * row_len];
            for i in 0..row_len {
                dst_row[i] += s_row[i] * kv;
            }
        }
    });
    out
}

pub fn gaussian_blur_f32(src: &ImageF32, ksize_x: usize, ksize_y: usize, sigma_x: f32) -> ImageF32 {
    let kx_n = if ksize_x == 0 {
        ((sigma_x * 6.0).round() as usize | 1).max(3)
    } else {
        ksize_x | 1
    };
    let ky_n = if ksize_y == 0 {
        kx_n
    } else {
        ksize_y | 1
    };
    let kx = gaussian_kernel_1d(kx_n, sigma_x);
    let ky = if kx_n == ky_n {
        kx.clone()
    } else {
        gaussian_kernel_1d(ky_n, sigma_x)
    };
    let data = convolve_1d_separable(&src.data, src.width, src.height, src.channels, &kx, &ky);
    ImageF32 {
        width: src.width,
        height: src.height,
        channels: src.channels,
        data,
    }
}

pub fn gaussian_blur_mask(src: &MaskF32, ksize: usize, sigma: f32) -> MaskF32 {
    let k = if ksize == 0 {
        ((sigma * 6.0).round() as usize | 1).max(3)
    } else {
        ksize | 1
    };
    let kernel = gaussian_kernel_1d(k, sigma);
    let data = convolve_1d_separable(&src.data, src.width, src.height, 1, &kernel, &kernel);
    MaskF32 {
        width: src.width,
        height: src.height,
        data,
    }
}

pub fn box_blur_f32(src: &ImageF32, ksize: usize) -> ImageF32 {
    let k = (ksize | 1).max(1);
    let kernel = vec![1.0f32 / k as f32; k];
    let data = convolve_1d_separable(&src.data, src.width, src.height, src.channels, &kernel, &kernel);
    ImageF32 {
        width: src.width,
        height: src.height,
        channels: src.channels,
        data,
    }
}

fn ellipse_offsets(kw: usize, kh: usize) -> Vec<(isize, isize)> {
    let kw = kw.max(1);
    let kh = kh.max(1);
    let rx = (kw / 2) as f32;
    let ry = (kh / 2) as f32;
    let cx = kw as isize / 2;
    let cy = kh as isize / 2;
    let mut offsets = Vec::new();
    for dy in 0..kh as isize {
        for dx in 0..kw as isize {
            let nx = if rx > 0.0 {
                (dx - cx) as f32 / rx
            } else {
                0.0
            };
            let ny = if ry > 0.0 {
                (dy - cy) as f32 / ry
            } else {
                0.0
            };
            if nx * nx + ny * ny <= 1.0 + 1e-4 {
                offsets.push((dx - cx, dy - cy));
            }
        }
    }
    if offsets.is_empty() {
        offsets.push((0, 0));
    }
    offsets
}

pub fn erode_mask(src: &MaskF32, kw: usize, kh: usize, elliptical: bool) -> MaskF32 {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let offsets = if elliptical {
        ellipse_offsets(kw, kh)
    } else {
        let rx = (kw.max(1) / 2) as isize;
        let ry = (kh.max(1) / 2) as isize;
        (-ry..=ry)
            .flat_map(|dy| (-rx..=rx).map(move |dx| (dx, dy)))
            .collect()
    };

    let mut out = vec![0.0f32; src.width * src.height];
    out.par_chunks_mut(src.width)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..src.width {
                let mut m = f32::INFINITY;
                for &(dx, dy) in &offsets {
                    let ix = border_index(x as isize + dx, src.width, BorderMode::Replicate)
                        .unwrap_or(0);
                    let iy = border_index(y as isize + dy, src.height, BorderMode::Replicate)
                        .unwrap_or(0);
                    m = m.min(src.data[iy * src.width + ix]);
                }
                row[x] = m;
            }
        });
    MaskF32 {
        width: src.width,
        height: src.height,
        data: out,
    }
}

pub fn dilate_mask(src: &MaskF32, kw: usize, kh: usize, elliptical: bool) -> MaskF32 {
    if src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let offsets = if elliptical {
        ellipse_offsets(kw, kh)
    } else {
        let rx = (kw.max(1) / 2) as isize;
        let ry = (kh.max(1) / 2) as isize;
        (-ry..=ry)
            .flat_map(|dy| (-rx..=rx).map(move |dx| (dx, dy)))
            .collect()
    };

    let mut out = vec![0.0f32; src.width * src.height];
    out.par_chunks_mut(src.width)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..src.width {
                let mut m = f32::NEG_INFINITY;
                for &(dx, dy) in &offsets {
                    let ix = border_index(x as isize + dx, src.width, BorderMode::Replicate)
                        .unwrap_or(0);
                    let iy = border_index(y as isize + dy, src.height, BorderMode::Replicate)
                        .unwrap_or(0);
                    m = m.max(src.data[iy * src.width + ix]);
                }
                row[x] = m;
            }
        });
    MaskF32 {
        width: src.width,
        height: src.height,
        data: out,
    }
}

pub fn morph_close_mask(src: &MaskF32, kw: usize, kh: usize, elliptical: bool) -> MaskF32 {
    let dilated = dilate_mask(src, kw, kh, elliptical);
    erode_mask(&dilated, kw, kh, elliptical)
}

/// Distance-based inward feathering for `[0, 1]` masks using a 2-pass chamfer distance transform.
/// Pixels outside (`mask <= 0.5`) remain `0.0`; interior pixels within `radius_px` of the boundary
/// ramp smoothly from `0.0` to `1.0` via smoothstep.
pub fn feather_mask_distance(mask: &MaskF32, radius_px: f32) -> MaskF32 {
    let w = mask.width;
    let h = mask.height;
    if w == 0 || h == 0 || radius_px <= 0.5 {
        return mask.clone();
    }
    const INF: f32 = 1e9;
    let mut dist = vec![INF; w * h];
    for (i, &v) in mask.data.iter().enumerate() {
        if v <= 0.5 {
            dist[i] = 0.0;
        }
    }
    // Forward pass (top-left -> bottom-right)
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut d = dist[idx];
            if d == 0.0 {
                continue;
            }
            if x > 0 {
                d = d.min(dist[idx - 1] + 1.0);
            }
            if y > 0 {
                d = d.min(dist[(y - 1) * w + x] + 1.0);
                if x > 0 {
                    d = d.min(dist[(y - 1) * w + (x - 1)] + std::f32::consts::SQRT_2);
                }
                if x + 1 < w {
                    d = d.min(dist[(y - 1) * w + (x + 1)] + std::f32::consts::SQRT_2);
                }
            }
            dist[idx] = d;
        }
    }
    // Backward pass (bottom-right -> top-left)
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            let mut d = dist[idx];
            if d == 0.0 {
                continue;
            }
            if x + 1 < w {
                d = d.min(dist[idx + 1] + 1.0);
            }
            if y + 1 < h {
                d = d.min(dist[(y + 1) * w + x] + 1.0);
                if x > 0 {
                    d = d.min(dist[(y + 1) * w + (x - 1)] + std::f32::consts::SQRT_2);
                }
                if x + 1 < w {
                    d = d.min(dist[(y + 1) * w + (x + 1)] + std::f32::consts::SQRT_2);
                }
            }
            dist[idx] = d;
        }
    }

    let inv_r = 1.0 / radius_px;
    let data = dist
        .into_par_iter()
        .zip(mask.data.par_iter())
        .map(|(d, &orig)| {
            if orig <= 0.0 {
                0.0
            } else {
                let t = (d * inv_r).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                (orig * s).clamp(0.0, 1.0)
            }
        })
        .collect();

    MaskF32 {
        width: w,
        height: h,
        data,
    }
}

pub fn draw_filled_ellipse(
    mask: &mut MaskF32,
    cx: f32,
    cy: f32,
    ax: f32,
    ay: f32,
    value: f32,
) {
    if ax <= 0.0 || ay <= 0.0 || mask.width == 0 || mask.height == 0 {
        return;
    }
    let x0 = ((cx - ax).floor() as isize).max(0) as usize;
    let x1 = ((cx + ax).ceil() as usize + 1).min(mask.width);
    let y0 = ((cy - ay).floor() as isize).max(0) as usize;
    let y1 = ((cy + ay).ceil() as usize + 1).min(mask.height);
    let inv_ax2 = 1.0 / (ax * ax);
    let inv_ay2 = 1.0 / (ay * ay);

    for y in y0..y1 {
        let dy = y as f32 - cy;
        let dy2 = dy * dy * inv_ay2;
        if dy2 > 1.0 {
            continue;
        }
        let row = &mut mask.data[y * mask.width..(y + 1) * mask.width];
        for x in x0..x1 {
            let dx = x as f32 - cx;
            if dx * dx * inv_ax2 + dy2 <= 1.0 {
                row[x] = value;
            }
        }
    }
}

pub fn fill_poly_mask(mask: &mut MaskF32, poly: &[[f32; 2]], value: f32) {
    if poly.len() < 3 || mask.width == 0 || mask.height == 0 {
        return;
    }
    let min_y = poly
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as usize;
    let max_y = (poly
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as usize
        + 1)
    .min(mask.height);

    let n = poly.len();
    let mut xs = Vec::with_capacity(n);
    for y in min_y..max_y {
        let py = y as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if (a[1] <= py && b[1] > py) || (b[1] <= py && a[1] > py) {
                let t = (py - a[1]) / (b[1] - a[1]);
                xs.push(a[0] + t * (b[0] - a[0]));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.chunks_exact(2) {
            let x0 = (pair[0].ceil() as isize).max(0) as usize;
            let x1 = ((pair[1].floor() as isize) + 1).clamp(0, mask.width as isize) as usize;
            let row = &mut mask.data[y * mask.width..(y + 1) * mask.width];
            for x in x0..x1 {
                row[x] = value;
            }
        }
    }
}

/// Compute squared Sobel gradient magnitude `gx^2 + gy^2` on a single-channel `f32` plane.
pub fn sobel_grad2_f32(plane: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let ym1 = border_index(y as isize - 1, h, BorderMode::Reflect101).unwrap_or(0);
        let yp1 = border_index(y as isize + 1, h, BorderMode::Reflect101).unwrap_or(0);
        for x in 0..w {
            let xm1 = border_index(x as isize - 1, w, BorderMode::Reflect101).unwrap_or(0);
            let xp1 = border_index(x as isize + 1, w, BorderMode::Reflect101).unwrap_or(0);

            let p00 = plane[ym1 * w + xm1];
            let p01 = plane[ym1 * w + x];
            let p02 = plane[ym1 * w + xp1];
            let p10 = plane[y * w + xm1];
            let p12 = plane[y * w + xp1];
            let p20 = plane[yp1 * w + xm1];
            let p21 = plane[yp1 * w + x];
            let p22 = plane[yp1 * w + xp1];

            let gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
            let gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
            row[x] = gx * gx + gy * gy;
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Arbitrary Odd-Dimension Laplacian Pyramid (`pyr_down` / `pyr_up(dst_w, dst_h)`)
// ---------------------------------------------------------------------------

/// Downsample `ImageF32` by 2 (`((w + 1) / 2, (h + 1) / 2)`) using OpenCV 5-tap `[1,4,6,4,1]/16` kernel.
pub fn pyr_down_f32(src: &ImageF32) -> ImageF32 {
    let w = src.width;
    let h = src.height;
    let ch = src.channels;
    if w <= 1 && h <= 1 {
        return src.clone();
    }
    let dw = (w + 1) / 2;
    let dh = (h + 1) / 2;
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];

    let h_stride = dw * ch;
    let s_stride = w * ch;
    let mut horiz = vec![0.0f32; h * h_stride];
    horiz.par_chunks_mut(h_stride).enumerate().for_each(|(y, dst_row)| {
        let s_row = &src.data[y * s_stride..(y + 1) * s_stride];
        for ox in 0..dw {
            let cx = (ox * 2) as isize;
            for c in 0..ch {
                let mut acc = 0.0f32;
                for (ki, &kv) in K.iter().enumerate() {
                    let ix = border_index(cx + ki as isize - 2, w, BorderMode::Reflect101)
                        .unwrap_or(0);
                    acc += s_row[ix * ch + c] * kv;
                }
                dst_row[ox * ch + c] = acc;
            }
        }
    });

    let mut out = vec![0.0f32; dh * h_stride];
    out.par_chunks_mut(h_stride).enumerate().for_each(|(oy, dst_row)| {
        let cy = (oy * 2) as isize;
        for (kj, &kv) in K.iter().enumerate() {
            let iy = border_index(cy + kj as isize - 2, h, BorderMode::Reflect101).unwrap_or(0);
            let s_row = &horiz[iy * h_stride..(iy + 1) * h_stride];
            for i in 0..h_stride {
                dst_row[i] += s_row[i] * kv;
            }
        }
    });

    ImageF32 {
        width: dw,
        height: dh,
        channels: ch,
        data: out,
    }
}

/// Upsample `ImageF32` to exact target dimensions `(dst_w, dst_h)` (supports arbitrary odd/even sizes).
/// Uses polyphase OpenCV 5-tap Gaussian interpolation: even `2k` -> `[1,6,1]/8`, odd `2k+1` -> `[4,4]/8`.
pub fn pyr_up_f32(src: &ImageF32, dst_w: usize, dst_h: usize) -> ImageF32 {
    let sw = src.width;
    let sh = src.height;
    let ch = src.channels;
    if dst_w == 0 || dst_h == 0 || sw == 0 || sh == 0 {
        return ImageF32::zeros(dst_w, dst_h, ch);
    }

    let h_stride = dst_w * ch;
    let s_stride = sw * ch;
    let mut horiz = vec![0.0f32; sh * h_stride];
    horiz.par_chunks_mut(h_stride).enumerate().for_each(|(y, dst_row)| {
        let s_row = &src.data[y * s_stride..(y + 1) * s_stride];
        for x in 0..dst_w {
            let k = (x / 2) as isize;
            if x % 2 == 0 {
                let xm1 = border_index(k - 1, sw, BorderMode::Reflect101).unwrap_or(0);
                let x0 = border_index(k, sw, BorderMode::Reflect101).unwrap_or(0);
                let xp1 = border_index(k + 1, sw, BorderMode::Reflect101).unwrap_or(0);
                for c in 0..ch {
                    dst_row[x * ch + c] = 0.125 * s_row[xm1 * ch + c]
                        + 0.75 * s_row[x0 * ch + c]
                        + 0.125 * s_row[xp1 * ch + c];
                }
            } else {
                let x0 = border_index(k, sw, BorderMode::Reflect101).unwrap_or(0);
                let xp1 = border_index(k + 1, sw, BorderMode::Reflect101).unwrap_or(0);
                for c in 0..ch {
                    dst_row[x * ch + c] =
                        0.5 * s_row[x0 * ch + c] + 0.5 * s_row[xp1 * ch + c];
                }
            }
        }
    });

    let mut out = vec![0.0f32; dst_h * h_stride];
    out.par_chunks_mut(h_stride).enumerate().for_each(|(y, dst_row)| {
        let k = (y / 2) as isize;
        if y % 2 == 0 {
            let ym1 = border_index(k - 1, sh, BorderMode::Reflect101).unwrap_or(0);
            let y0 = border_index(k, sh, BorderMode::Reflect101).unwrap_or(0);
            let yp1 = border_index(k + 1, sh, BorderMode::Reflect101).unwrap_or(0);
            let rm1 = &horiz[ym1 * h_stride..(ym1 + 1) * h_stride];
            let r0 = &horiz[y0 * h_stride..(y0 + 1) * h_stride];
            let rp1 = &horiz[yp1 * h_stride..(yp1 + 1) * h_stride];
            for i in 0..h_stride {
                dst_row[i] = 0.125 * rm1[i] + 0.75 * r0[i] + 0.125 * rp1[i];
            }
        } else {
            let y0 = border_index(k, sh, BorderMode::Reflect101).unwrap_or(0);
            let yp1 = border_index(k + 1, sh, BorderMode::Reflect101).unwrap_or(0);
            let r0 = &horiz[y0 * h_stride..(y0 + 1) * h_stride];
            let rp1 = &horiz[yp1 * h_stride..(yp1 + 1) * h_stride];
            for i in 0..h_stride {
                dst_row[i] = 0.5 * r0[i] + 0.5 * rp1[i];
            }
        }
    });

    ImageF32 {
        width: dst_w,
        height: dst_h,
        channels: ch,
        data: out,
    }
}

fn blend_linear_f32(src: &ImageF32, dst: &ImageF32, alpha: &MaskF32) -> ImageF32 {
    debug_assert_eq!(src.width, dst.width);
    debug_assert_eq!(src.height, dst.height);
    debug_assert_eq!(src.width, alpha.width);
    debug_assert_eq!(src.height, alpha.height);
    let ch = src.channels;
    let mut out = vec![0.0f32; src.data.len()];
    let row_len = src.width * ch;
    out.par_chunks_mut(row_len).enumerate().for_each(|(y, row)| {
        let a_row = &alpha.data[y * alpha.width..(y + 1) * alpha.width];
        let s_row = &src.data[y * row_len..(y + 1) * row_len];
        let d_row = &dst.data[y * row_len..(y + 1) * row_len];
        for x in 0..src.width {
            let a = a_row[x];
            let inv = 1.0 - a;
            let o = x * ch;
            for c in 0..ch {
                row[o + c] = s_row[o + c] * a + d_row[o + c] * inv;
            }
        }
    });
    ImageF32 {
        width: src.width,
        height: src.height,
        channels: ch,
        data: out,
    }
}

/// Multi-band Laplacian pyramid blend in pure `f32`, supporting arbitrary odd/even ROI sizes.
pub fn laplacian_pyramid_blend(
    src_roi: &ImageBgr,
    dst_roi: &ImageBgr,
    alpha_roi: &MaskF32,
    levels: usize,
) -> ImageBgr {
    let w = dst_roi.width;
    let h = dst_roi.height;
    if w == 0 || h == 0 {
        return dst_roi.clone();
    }
    let min_dim = w.min(h).max(2) as f32;
    let max_avail = (min_dim.log2().floor() as isize - 2).max(1) as usize;
    let max_levels = levels.min(max_avail).max(1);

    let src_f = src_roi.to_f32();
    let dst_f = dst_roi.to_f32();
    if max_levels < 2 {
        return blend_linear_f32(&src_f, &dst_f, alpha_roi).to_bgr_u8();
    }

    let mut g_src = Vec::with_capacity(max_levels + 1);
    let mut g_dst = Vec::with_capacity(max_levels + 1);
    let mut g_mask = Vec::with_capacity(max_levels + 1);
    g_src.push(src_f);
    g_dst.push(dst_f);
    g_mask.push(alpha_roi.to_image_f32());

    for _ in 0..max_levels {
        g_src.push(pyr_down_f32(g_src.last().unwrap()));
        g_dst.push(pyr_down_f32(g_dst.last().unwrap()));
        g_mask.push(pyr_down_f32(g_mask.last().unwrap()));
    }

    let top_m = MaskF32::from_image_f32(g_mask.last().unwrap().clone());
    let mut cur = blend_linear_f32(g_src.last().unwrap(), g_dst.last().unwrap(), &top_m);

    for i in (0..max_levels).rev() {
        let tw = g_src[i].width;
        let th = g_src[i].height;
        cur = pyr_up_f32(&cur, tw, th);
        let up_src = pyr_up_f32(&g_src[i + 1], tw, th);
        let up_dst = pyr_up_f32(&g_dst[i + 1], tw, th);

        let m = &g_mask[i].data;
        let gs = &g_src[i].data;
        let gd = &g_dst[i].data;
        let us = &up_src.data;
        let ud = &up_dst.data;
        let row_len = tw * 3;
        cur.data
            .par_chunks_mut(row_len)
            .enumerate()
            .for_each(|(y, row)| {
                let m_off = y * tw;
                let p_off = y * row_len;
                for x in 0..tw {
                    let a = m[m_off + x];
                    let inv = 1.0 - a;
                    let o = x * 3;
                    for c in 0..3 {
                        let ls = gs[p_off + o + c] - us[p_off + o + c];
                        let ld = gd[p_off + o + c] - ud[p_off + o + c];
                        row[o + c] += ls * a + ld * inv;
                    }
                }
            });
    }

    cur.to_bgr_u8()
}

/// Composite `crop_bgr` + `alpha_mask` back into `frame_bgr` over the tight ROI using `BlendMode`.
pub fn roi_warp_and_blend(
    frame_bgr: &mut ImageBgr,
    crop_bgr: &ImageBgr,
    alpha_mask: &MaskF32,
    forward_affine: &Affine2x3,
    blend_mode: BlendMode,
    pyr_levels: usize,
    pad: usize,
) {
    let Some(m_inv) = forward_affine.invert() else {
        return;
    };
    let cw = crop_bgr.width as f32;
    let ch = crop_bgr.height as f32;
    let corners = [[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]];
    let proj = m_inv.transform_points(&corners);

    let min_x = proj.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let min_y = proj.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_x = proj.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let max_y = proj.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);

    let pad_f = pad as f32;
    let x1 = ((min_x.floor() - pad_f).max(0.0) as usize).min(frame_bgr.width);
    let y1 = ((min_y.floor() - pad_f).max(0.0) as usize).min(frame_bgr.height);
    let x2 = ((max_x.ceil() + pad_f) as usize).min(frame_bgr.width);
    let y2 = ((max_y.ceil() + pad_f) as usize).min(frame_bgr.height);
    if x2 < x1 + 4 || y2 < y1 + 4 {
        return;
    }

    let roi_w = x2 - x1;
    let roi_h = y2 - y1;
    let mut m_roi_inv = m_inv;
    m_roi_inv.m[0][2] -= x1 as f32;
    m_roi_inv.m[1][2] -= y1 as f32;

    // `m_roi_inv` maps crop -> roi, which is `cv2.warpAffine(..., m_roi_inv)` forward direction.
    let warped_crop = warp_affine_bgr(
        crop_bgr,
        &m_roi_inv,
        roi_w,
        roi_h,
        Interpolation::Linear,
        BorderMode::Reflect101,
    );
    let mut warped_alpha = warp_affine_mask(
        alpha_mask,
        &m_roi_inv,
        roi_w,
        roi_h,
        BorderMode::Constant(0.0),
    );
    warped_alpha.clamp_01();

    let roi_orig = frame_bgr.crop_roi(x1, y1, x2, y2);
    let blended = if blend_mode == BlendMode::Laplacian && roi_w.min(roi_h) >= 24 {
        laplacian_pyramid_blend(&warped_crop, &roi_orig, &warped_alpha, pyr_levels)
    } else {
        let src_f = warped_crop.to_f32();
        let dst_f = roi_orig.to_f32();
        blend_linear_f32(&src_f, &dst_f, &warped_alpha).to_bgr_u8()
    };
    frame_bgr.blit_roi(x1, y1, &blended);
}

// ---------------------------------------------------------------------------
// Foreground Border Color Extrapolation
// ---------------------------------------------------------------------------

/// Bleed foreground colors outward into `mask == 0` border pixels before inverse affine warp
/// so outer Laplacian pyramid levels never halo source backdrop colors.
pub fn extrapolate_border_colors(
    crop_bgr: &ImageBgr,
    fg_mask: &MaskF32,
    core_thresh: f32,
    blur_ksize: usize,
) -> ImageBgr {
    if crop_bgr.width != fg_mask.width
        || crop_bgr.height != fg_mask.height
        || crop_bgr.width == 0
        || crop_bgr.height == 0
    {
        return crop_bgr.clone();
    }
    let mut max_w = 0.0f32;
    let mut min_w = 1.0f32;
    let mut core_w = vec![0.0f32; fg_mask.data.len()];
    for (i, &m) in fg_mask.data.iter().enumerate() {
        let cw = if m > core_thresh { 1.0 } else { 0.0 };
        core_w[i] = cw;
        max_w = max_w.max(cw);
        min_w = min_w.min(cw);
    }
    if max_w <= 0.0 || min_w > 0.5 {
        return crop_bgr.clone();
    }

    let k = (blur_ksize | 1).max(5);
    let sigma = k as f32 * 0.28;
    let kernel = gaussian_kernel_1d(k, sigma);
    let w_blur = convolve_1d_separable(
        &core_w,
        crop_bgr.width,
        crop_bgr.height,
        1,
        &kernel,
        &kernel,
    );

    let mut weighted_c = vec![0.0f32; crop_bgr.data.len()];
    for (i, px) in crop_bgr.data.chunks_exact(3).enumerate() {
        let w = core_w[i];
        let o = i * 3;
        weighted_c[o] = px[0] as f32 * w;
        weighted_c[o + 1] = px[1] as f32 * w;
        weighted_c[o + 2] = px[2] as f32 * w;
    }
    let c_blur = convolve_1d_separable(
        &weighted_c,
        crop_bgr.width,
        crop_bgr.height,
        3,
        &kernel,
        &kernel,
    );

    let denom_span = (core_thresh - 0.15).max(0.05);
    let mut out = vec![0u8; crop_bgr.data.len()];
    out.par_chunks_mut(crop_bgr.width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let m_off = y * crop_bgr.width;
            let p_off = m_off * 3;
            for x in 0..crop_bgr.width {
                let m = fg_mask.data[m_off + x];
                let bw = ((m - 0.15) / denom_span).clamp(0.0, 1.0);
                let wb = w_blur[m_off + x].max(1e-4);
                let o = x * 3;
                for c in 0..3 {
                    let orig = crop_bgr.data[p_off + o + c] as f32;
                    let ext = c_blur[p_off + o + c] / wb;
                    let val = orig * bw + ext * (1.0 - bw);
                    row[o + c] = (val + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });

    ImageBgr {
        width: crop_bgr.width,
        height: crop_bgr.height,
        data: out,
    }
}

// ---------------------------------------------------------------------------
// Continuous `f32` OpenCV-Scale `[0.0, 255.0]` `sRGB <-> XYZ <-> L*a*b*`
// ---------------------------------------------------------------------------

#[inline]
pub fn bgr_pixel_to_lab_f32(b: f32, g: f32, r: f32) -> [f32; 3] {
    #[inline]
    fn inv_srgb(v: f32) -> f32 {
        let c = (v * (1.0 / 255.0)).clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    #[inline]
    fn lab_f(t: f32) -> f32 {
        if t > 0.0088564516 {
            t.cbrt()
        } else {
            7.787037 * t + (16.0 / 116.0)
        }
    }

    let rl = inv_srgb(r);
    let gl = inv_srgb(g);
    let bl = inv_srgb(b);

    let x = 0.412453 * rl + 0.357580 * gl + 0.180423 * bl;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = 0.019334 * rl + 0.119193 * gl + 0.950227 * bl;

    let fx = lab_f(x / 0.950456);
    let fy = lab_f(y);
    let fz = lab_f(z / 1.088754);

    let l_star = 116.0 * fy - 16.0;
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);

    [
        (l_star * 2.55).clamp(0.0, 255.0),
        (a_star + 128.0).clamp(0.0, 255.0),
        (b_star + 128.0).clamp(0.0, 255.0),
    ]
}

#[inline]
pub fn lab_f32_to_bgr_f32(l_cv: f32, a_cv: f32, b_cv: f32) -> [f32; 3] {
    #[inline]
    fn lab_f_inv(t: f32) -> f32 {
        if t > 6.0 / 29.0 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787037
        }
    }

    #[inline]
    fn compand_srgb(c: f32) -> f32 {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).clamp(0.0, 255.0)
    }

    let l_star = l_cv / 2.55;
    let a_star = a_cv - 128.0;
    let b_star = b_cv - 128.0;

    let fy = (l_star + 16.0) / 116.0;
    let fx = fy + a_star / 500.0;
    let fz = fy - b_star / 200.0;

    let x = 0.950456 * lab_f_inv(fx);
    let y = lab_f_inv(fy);
    let z = 1.088754 * lab_f_inv(fz);

    let rl = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let gl = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;

    [compand_srgb(bl), compand_srgb(gl), compand_srgb(rl)]
}

/// Convert `ImageBgr` -> continuous `f32` OpenCV-scale `[0.0, 255.0]` `L*a*b*` without `u8` rounding.
pub fn bgr_to_lab_f32(img: &ImageBgr) -> ImageF32 {
    let mut data = vec![0.0f32; img.width * img.height * 3];
    data.par_chunks_mut(img.width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let s_off = y * img.width * 3;
            for x in 0..img.width {
                let o = x * 3;
                let lab = bgr_pixel_to_lab_f32(
                    img.data[s_off + o] as f32,
                    img.data[s_off + o + 1] as f32,
                    img.data[s_off + o + 2] as f32,
                );
                dst_row[o] = lab[0];
                dst_row[o + 1] = lab[1];
                dst_row[o + 2] = lab[2];
            }
        });
    ImageF32 {
        width: img.width,
        height: img.height,
        channels: 3,
        data,
    }
}

/// Convert continuous `f32` OpenCV-scale `[0.0, 255.0]` `L*a*b*` -> `ImageBgr`.
pub fn lab_f32_to_bgr(lab: &ImageF32) -> ImageBgr {
    debug_assert_eq!(lab.channels, 3);
    let mut data = vec![0u8; lab.width * lab.height * 3];
    data.par_chunks_mut(lab.width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let s_off = y * lab.width * 3;
            for x in 0..lab.width {
                let o = x * 3;
                let bgr = lab_f32_to_bgr_f32(
                    lab.data[s_off + o],
                    lab.data[s_off + o + 1],
                    lab.data[s_off + o + 2],
                );
                dst_row[o] = (bgr[0] + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[o + 1] = (bgr[1] + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[o + 2] = (bgr[2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: lab.width,
        height: lab.height,
        data,
    }
}

fn masked_lab_mean_std(lab: &ImageF32, mask: &[f32], thresh: f32) -> Option<([f32; 3], [f32; 3])> {
    let mut count = 0usize;
    let mut sum = [0.0f64; 3];
    for (i, &m) in mask.iter().enumerate() {
        if m > thresh {
            let o = i * 3;
            sum[0] += lab.data[o] as f64;
            sum[1] += lab.data[o + 1] as f64;
            sum[2] += lab.data[o + 2] as f64;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / count as f64;
    let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    let mut var = [0.0f64; 3];
    for (i, &m) in mask.iter().enumerate() {
        if m > thresh {
            let o = i * 3;
            let d0 = lab.data[o] as f64 - mean[0];
            let d1 = lab.data[o + 1] as f64 - mean[1];
            let d2 = lab.data[o + 2] as f64 - mean[2];
            var[0] += d0 * d0;
            var[1] += d1 * d1;
            var[2] += d2 * d2;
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
}

fn smooth_color_stats(
    color_state: Option<&mut HashMap<u64, ([f32; 3], [f32; 3])>>,
    track_id: Option<u64>,
    d_mean: [f32; 3],
    d_std: [f32; 3],
    temporal_alpha: f32,
) -> ([f32; 3], [f32; 3]) {
    let (Some(state), Some(tid)) = (color_state, track_id) else {
        return (d_mean, d_std);
    };
    if temporal_alpha <= 0.0 {
        return (d_mean, d_std);
    }
    if let Some(&(p_mean, p_std)) = state.get(&tid) {
        let l_jump = (d_mean[0] - p_mean[0]).abs();
        let ab_jump = (d_mean[1] - p_mean[1]).hypot(d_mean[2] - p_mean[2]);
        if l_jump > 22.0 || ab_jump > 14.0 {
            state.insert(tid, (d_mean, d_std));
            return (d_mean, d_std);
        }
        let a = (1.0 - temporal_alpha * 0.65).clamp(0.28, 1.0);
        let sm_mean = [
            p_mean[0] + a * (d_mean[0] - p_mean[0]),
            p_mean[1] + a * (d_mean[1] - p_mean[1]),
            p_mean[2] + a * (d_mean[2] - p_mean[2]),
        ];
        let sm_std = [
            p_std[0] + a * (d_std[0] - p_std[0]),
            p_std[1] + a * (d_std[1] - p_std[1]),
            p_std[2] + a * (d_std[2] - p_std[2]),
        ];
        state.insert(tid, (sm_mean, sm_std));
        return (sm_mean, sm_std);
    }
    state.insert(tid, (d_mean, d_std));
    (d_mean, d_std)
}

/// Continuous `f32` `SpatialLab` / `Lab` / `Rct` color & lighting transfer (`SPEC.md` §5.3.6).
pub fn apply_color_transfer(
    swapped_bgr: &ImageBgr,
    target_bgr: &ImageBgr,
    mask: &MaskF32,
    mode: ColorTransferMode,
    target_mask: Option<&MaskF32>,
    color_state: Option<&mut HashMap<u64, ([f32; 3], [f32; 3])>>,
    track_id: Option<u64>,
    temporal_alpha: f32,
) -> ImageBgr {
    if mode == ColorTransferMode::None {
        return swapped_bgr.clone();
    }
    let w = swapped_bgr.width;
    let h = swapped_bgr.height;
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

    let mut src_lab = bgr_to_lab_f32(swapped_bgr);
    let dst_lab = bgr_to_lab_f32(&target_aligned);

    let Some((s_mean, s_std)) = masked_lab_mean_std(&src_lab, &mask_aligned.data, 0.25) else {
        return swapped_bgr.clone();
    };
    let dst_mask_slice = use_tgt_mask
        .map(|m| m.data.as_slice())
        .unwrap_or(&mask_aligned.data);
    let Some((d_mean_raw, d_std_raw)) = masked_lab_mean_std(&dst_lab, dst_mask_slice, 0.25) else {
        return swapped_bgr.clone();
    };
    let (d_mean, d_std) =
        smooth_color_stats(color_state, track_id, d_mean_raw, d_std_raw, temporal_alpha);

    if mode == ColorTransferMode::SpatialLab {
        let k = (w.min(h) / 4).max(15) | 1;
        let kernel = gaussian_kernel_1d(k, 0.0);
        let src_w: Vec<f32> = mask_aligned
            .data
            .iter()
            .map(|&v| v.clamp(0.0, 1.0))
            .collect();
        let dst_w: Vec<f32> = use_tgt_mask
            .map(|m| m.data.iter().map(|&v| v.clamp(0.0, 1.0)).collect())
            .unwrap_or_else(|| src_w.clone());

        let src_wb = convolve_1d_separable(&src_w, w, h, 1, &kernel, &kernel);
        let dst_wb = convolve_1d_separable(&dst_w, w, h, 1, &kernel, &kernel);

        let ratio_l = (d_std[0] / s_std[0]).clamp(0.78, 1.28);
        let l_scale = 0.55 + 0.45 * ratio_l;
        let n_px = w * h;
        let mut l_contrast = vec![0.0f32; n_px];
        let mut l_contrast_w = vec![0.0f32; n_px];
        let mut dst_l_w = vec![0.0f32; n_px];
        for i in 0..n_px {
            let lc = s_mean[0] + (src_lab.data[i * 3] - s_mean[0]) * l_scale;
            l_contrast[i] = lc;
            l_contrast_w[i] = lc * src_w[i];
            dst_l_w[i] = dst_lab.data[i * 3] * dst_w[i];
        }
        let src_low_l = convolve_1d_separable(&l_contrast_w, w, h, 1, &kernel, &kernel);
        let dst_low_l = convolve_1d_separable(&dst_l_w, w, h, 1, &kernel, &kernel);

        for i in 0..n_px {
            let valid_field = (src_wb[i].min(dst_wb[i]) * 3.0).clamp(0.0, 1.0);
            let sl = src_low_l[i] / src_wb[i].max(1e-4);
            let dl = dst_low_l[i] / dst_wb[i].max(1e-4);
            let delta_l = ((dl - sl) * 0.88).clamp(-48.0, 48.0) * valid_field;
            src_lab.data[i * 3] = (l_contrast[i] + delta_l).clamp(0.0, 255.0);
        }

        for ch in [1usize, 2usize] {
            let ratio = (d_std[ch] / s_std[ch]).clamp(0.72, 1.32);
            let mut ch_glob = vec![0.0f32; n_px];
            let mut ch_glob_w = vec![0.0f32; n_px];
            let mut dst_c_w = vec![0.0f32; n_px];
            for i in 0..n_px {
                let cg = (src_lab.data[i * 3 + ch] - s_mean[ch]) * ratio + d_mean[ch];
                ch_glob[i] = cg;
                ch_glob_w[i] = cg * src_w[i];
                dst_c_w[i] = dst_lab.data[i * 3 + ch] * dst_w[i];
            }
            let src_low_c = convolve_1d_separable(&ch_glob_w, w, h, 1, &kernel, &kernel);
            let dst_low_c = convolve_1d_separable(&dst_c_w, w, h, 1, &kernel, &kernel);
            for i in 0..n_px {
                let valid_field = (src_wb[i].min(dst_wb[i]) * 3.0).clamp(0.0, 1.0);
                let sc = src_low_c[i] / src_wb[i].max(1e-4);
                let dc = dst_low_c[i] / dst_wb[i].max(1e-4);
                let delta_c = ((dc - sc) * 0.35).clamp(-16.0, 16.0) * valid_field;
                src_lab.data[i * 3 + ch] = (ch_glob[i] + delta_c).clamp(0.0, 255.0);
            }
        }
        return lab_f32_to_bgr(&src_lab);
    }

    let (ratio_lo, ratio_hi) = if mode == ColorTransferMode::Rct {
        (0.75f32, 1.30f32)
    } else {
        (0.68f32, 1.40f32)
    };
    let ratios = [
        (d_std[0] / s_std[0]).clamp(ratio_lo, ratio_hi),
        (d_std[1] / s_std[1]).clamp(ratio_lo, ratio_hi),
        (d_std[2] / s_std[2]).clamp(ratio_lo, ratio_hi),
    ];
    src_lab.data.par_chunks_mut(3).for_each(|px| {
        for ch in 0..3 {
            px[ch] = ((px[ch] - s_mean[ch]) * ratios[ch] + d_mean[ch]).clamp(0.0, 255.0);
        }
    });
    lab_f32_to_bgr(&src_lab)
}

pub fn apply_high_pass_detail_boost(
    restored_bgr: &ImageBgr,
    pre_restore_bgr: &ImageBgr,
    boost: f32,
) -> ImageBgr {
    let b = boost.clamp(0.0, 1.0);
    if b <= 0.001 {
        return restored_bgr.clone();
    }
    let w = restored_bgr.width;
    let h = restored_bgr.height;
    let pre = if pre_restore_bgr.width != w || pre_restore_bgr.height != h {
        std::borrow::Cow::Owned(resize_bgr(pre_restore_bgr, w, h, Interpolation::Linear))
    } else {
        std::borrow::Cow::Borrowed(pre_restore_bgr)
    };

    let mut rst_lab = bgr_to_lab_f32(restored_bgr);
    let pre_lab = bgr_to_lab_f32(&pre);
    let pre_l: Vec<f32> = pre_lab.data.iter().step_by(3).copied().collect();
    let k = gaussian_kernel_1d(5, 1.2);
    let low_l = convolve_1d_separable(&pre_l, w, h, 1, &k, &k);

    let scale = b * 0.42;
    for i in 0..w * h {
        let hp = (pre_l[i] - low_l[i]).clamp(-14.0, 14.0);
        rst_lab.data[i * 3] = (rst_lab.data[i * 3] + hp * scale).clamp(0.0, 255.0);
    }
    lab_f32_to_bgr(&rst_lab)
}

/// Edge-gated sensor grain & micro-texture transfer in continuous `f32` `L*a*b*`.
pub fn transfer_scene_skin_grain(
    swapped_bgr: &ImageBgr,
    target_bgr: &ImageBgr,
    skin_mask: Option<&MaskF32>,
    detail_boost: f32,
    has_restorer: bool,
) -> ImageBgr {
    let b = detail_boost.clamp(0.0, 1.0);
    if b <= 0.01 && has_restorer {
        return swapped_bgr.clone();
    }
    let w = swapped_bgr.width;
    let h = swapped_bgr.height;
    let tgt = if target_bgr.width != w || target_bgr.height != h {
        std::borrow::Cow::Owned(resize_bgr(target_bgr, w, h, Interpolation::Linear))
    } else {
        std::borrow::Cow::Borrowed(target_bgr)
    };

    let mut swp_lab = bgr_to_lab_f32(swapped_bgr);
    let n_px = w * h;
    let mut l_swp: Vec<f32> = swp_lab.data.iter().step_by(3).copied().collect();

    let w_skin: Vec<f32> = match skin_mask {
        Some(sm) => {
            if sm.width != w || sm.height != h {
                resize_mask(sm, w, h)
                    .data
                    .into_iter()
                    .map(|v| v.clamp(0.0, 1.0))
                    .collect()
            } else {
                sm.data.iter().map(|&v| v.clamp(0.0, 1.0)).collect()
            }
        }
        None => vec![0.75f32; n_px],
    };

    if !has_restorer {
        let k = gaussian_kernel_1d(7, 1.0);
        let l_blur = convolve_1d_separable(&l_swp, w, h, 1, &k, &k);
        let s = 0.28 * (0.5 + 0.5 * b);
        for i in 0..n_px {
            let diff = (l_swp[i] - l_blur[i]).clamp(-16.0, 16.0);
            l_swp[i] = (l_swp[i] + diff * s).clamp(0.0, 255.0);
        }
    }

    if b > 0.01 {
        let tgt_lab = bgr_to_lab_f32(&tgt);
        let tgt_l: Vec<f32> = tgt_lab.data.iter().step_by(3).copied().collect();
        let k = gaussian_kernel_1d(5, 0.9);
        let tgt_blur = convolve_1d_separable(&tgt_l, w, h, 1, &k, &k);
        let grad2 = sobel_grad2_f32(&tgt_l, w, h);
        let gain = if has_restorer { 0.36 } else { 0.18 } * b;
        let inv_thresh2 = 1.0 / (22.0 * 22.0);
        for i in 0..n_px {
            let fine = (tgt_l[i] - tgt_blur[i]).clamp(-8.5, 8.5);
            let flat_gate = 1.0 / (1.0 + grad2[i] * inv_thresh2);
            let grain = fine * flat_gate;
            l_swp[i] = (l_swp[i] + grain * (gain * w_skin[i])).clamp(0.0, 255.0);
        }
    }

    for i in 0..n_px {
        swp_lab.data[i * 3] = l_swp[i];
    }
    lab_f32_to_bgr(&swp_lab)
}

// ---------------------------------------------------------------------------
// Landmark-Aware Beauty Adjustments
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct BeautyParams {
    pub smooth: f32,
    pub brighten: f32,
    pub whiten: f32,
    pub thin_face: f32,
    pub big_eye: f32,
    pub lip_tint: f32,
    pub lip_color: String,
    pub blusher: f32,
    pub sharpness: f32,
}

fn parse_hex_bgr(hex_color: &str) -> [f32; 3] {
    let cleaned = hex_color.trim().trim_start_matches('#');
    if cleaned.len() != 6 {
        return [97.0, 75.0, 200.0];
    }
    let Ok(r) = u8::from_str_radix(&cleaned[0..2], 16) else {
        return [97.0, 75.0, 200.0];
    };
    let Ok(g) = u8::from_str_radix(&cleaned[2..4], 16) else {
        return [97.0, 75.0, 200.0];
    };
    let Ok(b) = u8::from_str_radix(&cleaned[4..6], 16) else {
        return [97.0, 75.0, 200.0];
    };
    [b as f32, g as f32, r as f32]
}

fn bilateral_filter_bgr(src: &ImageBgr, radius: isize, sigma_color: f32, sigma_space: f32) -> ImageBgr {
    let w = src.width;
    let h = src.height;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let inv_2sc2 = -0.5 / (sigma_color * sigma_color).max(1.0);
    let inv_2ss2 = -0.5 / (sigma_space * sigma_space).max(1.0);
    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let c0 = src.pixel(x, y);
            let mut sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for dy in -radius..=radius {
                let iy = border_index(y as isize + dy, h, BorderMode::Reflect101).unwrap_or(0);
                for dx in -radius..=radius {
                    let dist2 = (dx * dx + dy * dy) as f32;
                    if dist2 > (radius * radius) as f32 {
                        continue;
                    }
                    let ix = border_index(x as isize + dx, w, BorderMode::Reflect101).unwrap_or(0);
                    let p = src.pixel(ix, iy);
                    let db = p[0] as f32 - c0[0] as f32;
                    let dg = p[1] as f32 - c0[1] as f32;
                    let dr = p[2] as f32 - c0[2] as f32;
                    let color2 = db * db + dg * dg + dr * dr;
                    let wt = (dist2 * inv_2ss2 + color2 * inv_2sc2).exp();
                    sum[0] += p[0] as f32 * wt;
                    sum[1] += p[1] as f32 * wt;
                    sum[2] += p[2] as f32 * wt;
                    w_sum += wt;
                }
            }
            let inv = 1.0 / w_sum.max(1e-6);
            let o = x * 3;
            row[o] = (sum[0] * inv + 0.5).clamp(0.0, 255.0) as u8;
            row[o + 1] = (sum[1] * inv + 0.5).clamp(0.0, 255.0) as u8;
            row[o + 2] = (sum[2] * inv + 0.5).clamp(0.0, 255.0) as u8;
        }
    });
    ImageBgr {
        width: w,
        height: h,
        data: out,
    }
}

fn warp_roi_beauty_landmarks(
    roi: &ImageBgr,
    local_pts: &[[f32; 2]],
    thin_face: f32,
    big_eye: f32,
) -> ImageBgr {
    if roi.width < 16 || roi.height < 16 || local_pts.len() < 68 {
        return roi.clone();
    }
    let rw = roi.width;
    let rh = roi.height;
    let mut map_x = vec![0.0f32; rw * rh];
    let mut map_y = vec![0.0f32; rw * rh];
    for y in 0..rh {
        for x in 0..rw {
            map_x[y * rw + x] = x as f32;
            map_y[y * rw + x] = y as f32;
        }
    }

    if big_eye > 0.001 {
        let mean_pts = |slice: &[[f32; 2]]| -> [f32; 2] {
            let n = slice.len() as f32;
            [
                slice.iter().map(|p| p[0]).sum::<f32>() / n,
                slice.iter().map(|p| p[1]).sum::<f32>() / n,
            ]
        };
        let le = mean_pts(&local_pts[36..42]);
        let re = mean_pts(&local_pts[42..48]);
        let eye_dist = (re[0] - le[0]).hypot(re[1] - le[1]).max(10.0);
        let radius = eye_dist * 0.28;
        let r2_max = radius * radius;
        let k = big_eye.clamp(0.0, 1.0) * 0.30;

        for [cx, cy] in [le, re] {
            for y in 0..rh {
                let dy = y as f32 - cy;
                for x in 0..rw {
                    let dx = x as f32 - cx;
                    let dist2 = dx * dx + dy * dy;
                    if dist2 < r2_max {
                        let norm2 = dist2 / r2_max;
                        let factor = 1.0 - k * (1.0 - norm2).powi(2);
                        map_x[y * rw + x] = cx + dx * factor;
                        map_y[y * rw + x] = cy + dy * factor;
                    }
                }
            }
        }
    }

    if thin_face > 0.001 {
        let nose_tip = local_pts[30];
        let anchors = [local_pts[4], local_pts[6], local_pts[10], local_pts[12]];
        let face_span = (local_pts[16][0] - local_pts[0][0])
            .hypot(local_pts[16][1] - local_pts[0][1])
            .max(20.0);
        let radius = face_span * 0.28;
        let r2_max = radius * radius;
        let strength = thin_face.clamp(0.0, 1.0) * 0.14;

        for anchor in anchors {
            let pull_x = nose_tip[0] - anchor[0];
            let pull_y = nose_tip[1] - anchor[1];
            for y in 0..rh {
                let dy = y as f32 - anchor[1];
                for x in 0..rw {
                    let dx = x as f32 - anchor[0];
                    let dist2 = dx * dx + dy * dy;
                    if dist2 < r2_max {
                        let w = (1.0 - dist2 / r2_max).powi(2) * strength;
                        map_x[y * rw + x] -= pull_x * w;
                        map_y[y * rw + x] -= pull_y * w;
                    }
                }
            }
        }
    }

    remap_bgr(roi, &map_x, &map_y, rw, rh, BorderMode::Reflect101)
}

fn convex_hull_2d(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f32; 2]> = Vec::new();
    for &p in &sorted {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len() + 1;
    for &p in sorted.iter().rev() {
        while hull.len() >= lower_len
            && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull
}

/// Landmark-aware beauty reshaping, makeup, smoothing, brightening, whitening, and sharpening.
pub fn apply_beauty_postprocess(
    frame: &mut ImageBgr,
    params: &BeautyParams,
    face_boxes: &[[f32; 4]],
    face_landmarks_68: &[Vec<[f32; 2]>],
) {
    let smooth = params.smooth.clamp(0.0, 1.0);
    let brighten = params.brighten.clamp(-1.0, 1.0);
    let whiten = params.whiten.clamp(0.0, 1.0);
    let thin_face = params.thin_face.clamp(0.0, 1.0);
    let big_eye = params.big_eye.clamp(0.0, 1.0);
    let lip_tint = params.lip_tint.clamp(0.0, 1.0);
    let blusher = params.blusher.clamp(0.0, 1.0);
    let sharpness = params.sharpness.clamp(0.0, 1.0);

    let has_any = smooth > 0.001
        || brighten.abs() > 0.001
        || whiten > 0.001
        || thin_face > 0.001
        || big_eye > 0.001
        || lip_tint > 0.001
        || blusher > 0.001
        || sharpness > 0.001;
    if !has_any || frame.width == 0 || frame.height == 0 {
        return;
    }

    let fw = frame.width;
    let fh = frame.height;

    if !face_landmarks_68.is_empty()
        && (thin_face > 0.001
            || big_eye > 0.001
            || lip_tint > 0.001
            || blusher > 0.001
            || whiten > 0.001
            || smooth > 0.001)
    {
        let lip_bgr = parse_hex_bgr(&params.lip_color);
        for (idx, kps68) in face_landmarks_68.iter().enumerate() {
            if kps68.len() < 68 {
                continue;
            }
            let (bx1, by1, bx2, by2) = if idx < face_boxes.len() {
                (
                    face_boxes[idx][0],
                    face_boxes[idx][1],
                    face_boxes[idx][2],
                    face_boxes[idx][3],
                )
            } else {
                let min_x = kps68.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
                let min_y = kps68.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
                let max_x = kps68.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
                let max_y = kps68.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
                (min_x, min_y, max_x, max_y)
            };
            let pad_x = ((bx2 - bx1) * 0.22).max(12.0);
            let pad_y = ((by2 - by1) * 0.22).max(12.0);
            let rx1 = ((bx1 - pad_x).floor().max(0.0) as usize).min(fw);
            let ry1 = ((by1 - pad_y).floor().max(0.0) as usize).min(fh);
            let rx2 = ((bx2 + pad_x).ceil() as usize).min(fw);
            let ry2 = ((by2 + pad_y).ceil() as usize).min(fh);
            if rx2 <= rx1 + 8 || ry2 <= ry1 + 8 {
                continue;
            }

            let mut roi = frame.crop_roi(rx1, ry1, rx2, ry2);
            let local_pts: Vec<[f32; 2]> = kps68
                .iter()
                .map(|&[px, py]| [px - rx1 as f32, py - ry1 as f32])
                .collect();

            if thin_face > 0.001 || big_eye > 0.001 {
                roi = warp_roi_beauty_landmarks(&roi, &local_pts, thin_face, big_eye);
            }

            let rw = roi.width;
            let rh = roi.height;

            if smooth > 0.001 {
                let sigma_color = 20.0 + smooth * 45.0;
                let filt = if rw.max(rh) > 384 {
                    let small = resize_bgr(&roi, (rw / 2).max(1), (rh / 2).max(1), Interpolation::Linear);
                    let f_sm = bilateral_filter_bgr(&small, 2, sigma_color, 12.0);
                    resize_bgr(&f_sm, rw, rh, Interpolation::Linear)
                } else {
                    bilateral_filter_bgr(&roi, 2, sigma_color, 12.0)
                };
                let mut skin_s_mask = MaskF32::zeros(rw, rh);
                let hull = convex_hull_2d(&local_pts[..27]);
                fill_poly_mask(&mut skin_s_mask, &hull, 1.0);
                fill_poly_mask(&mut skin_s_mask, &local_pts[36..42], 0.0);
                fill_poly_mask(&mut skin_s_mask, &local_pts[42..48], 0.0);
                fill_poly_mask(&mut skin_s_mask, &local_pts[48..60], 0.0);
                let sk_k = ((rw.min(rh) as f32 * 0.04).round() as usize).max(3) | 1;
                let skin_w = gaussian_blur_mask(&skin_s_mask, sk_k, 0.0);
                let scale = smooth * 0.75;
                for i in 0..rw * rh {
                    let w = (skin_w.data[i] * scale).clamp(0.0, 1.0);
                    let o = i * 3;
                    for c in 0..3 {
                        let v = roi.data[o + c] as f32 * (1.0 - w) + filt.data[o + c] as f32 * w;
                        roi.data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }

            if whiten > 0.001 {
                let mut w_mask = MaskF32::zeros(rw, rh);
                let hull = convex_hull_2d(&local_pts[..27]);
                fill_poly_mask(&mut w_mask, &hull, 1.0);
                let wk = ((rw.min(rh) as f32 * 0.12).round() as usize).max(3) | 1;
                let w_blur = gaussian_blur_mask(&w_mask, wk, 0.0);
                let mut lab = bgr_to_lab_f32(&roi);
                let strength = whiten * 0.35;
                for i in 0..rw * rh {
                    let wm = w_blur.data[i] * strength;
                    lab.data[i * 3] = (lab.data[i * 3] + 22.0 * wm).clamp(0.0, 255.0);
                    lab.data[i * 3 + 2] = (lab.data[i * 3 + 2] - 4.0 * wm).clamp(0.0, 255.0);
                }
                roi = lab_f32_to_bgr(&lab);
            }

            if lip_tint > 0.001 {
                let mut l_mask = MaskF32::zeros(rw, rh);
                fill_poly_mask(&mut l_mask, &local_pts[48..60], 1.0);
                let l_blur = gaussian_blur_mask(&l_mask, 5, 0.0);
                let strength = lip_tint * 0.55;
                for i in 0..rw * rh {
                    let w = (l_blur.data[i] * strength).clamp(0.0, 1.0);
                    let o = i * 3;
                    for c in 0..3 {
                        let v = roi.data[o + c] as f32 * (1.0 - w) + lip_bgr[c] * w;
                        roi.data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }

            if blusher > 0.001 {
                let mut b_mask = MaskF32::zeros(rw, rh);
                let cheek_r = ((local_pts[16][0] - local_pts[0][0])
                    .hypot(local_pts[16][1] - local_pts[0][1])
                    * 0.11)
                    .round()
                    .max(4.0);
                let lc = [
                    (local_pts[36][0] + local_pts[2][0]) * 0.5,
                    (local_pts[36][1] + local_pts[2][1]) * 0.5 + cheek_r * 0.8,
                ];
                let rc = [
                    (local_pts[45][0] + local_pts[14][0]) * 0.5,
                    (local_pts[45][1] + local_pts[14][1]) * 0.5 + cheek_r * 0.8,
                ];
                draw_filled_ellipse(&mut b_mask, lc[0], lc[1], cheek_r, cheek_r, 1.0);
                draw_filled_ellipse(&mut b_mask, rc[0], rc[1], cheek_r, cheek_r, 1.0);
                let bk = ((cheek_r as usize * 2) | 1).max(5);
                let b_blur = gaussian_blur_mask(&b_mask, bk, 0.0);
                let blush_bgr = [110.0f32, 105.0, 225.0];
                let strength = blusher * 0.35;
                for i in 0..rw * rh {
                    let w = (b_blur.data[i] * strength).clamp(0.0, 1.0);
                    let o = i * 3;
                    for c in 0..3 {
                        let v = roi.data[o + c] as f32 * (1.0 - w) + blush_bgr[c] * w;
                        roi.data[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }

            frame.blit_roi(rx1, ry1, &roi);
        }
    } else if smooth > 0.001 {
        let mut regions: Vec<(usize, usize, usize, usize)> = Vec::new();
        if !face_boxes.is_empty() {
            for &[x1, y1, x2, y2] in face_boxes {
                let pad_x = (x2 - x1) * 0.15;
                let pad_y = (y2 - y1) * 0.15;
                let rx1 = ((x1 - pad_x).floor().max(0.0) as usize).min(fw);
                let ry1 = ((y1 - pad_y).floor().max(0.0) as usize).min(fh);
                let rx2 = ((x2 + pad_x).ceil() as usize).min(fw);
                let ry2 = ((y2 + pad_y).ceil() as usize).min(fh);
                if rx2 > rx1 && ry2 > ry1 {
                    regions.push((rx1, ry1, rx2, ry2));
                }
            }
        } else {
            regions.push((0, 0, fw, fh));
        }

        let sigma_color = 20.0 + smooth * 45.0;
        let alpha = smooth * 0.75;
        for (rx1, ry1, rx2, ry2) in regions {
            let mut roi = frame.crop_roi(rx1, ry1, rx2, ry2);
            let rw = roi.width;
            let rh = roi.height;
            let filt = if rw.max(rh) > 384 {
                let small = resize_bgr(&roi, (rw / 2).max(1), (rh / 2).max(1), Interpolation::Linear);
                let f_sm = bilateral_filter_bgr(&small, 2, sigma_color, 12.0);
                resize_bgr(&f_sm, rw, rh, Interpolation::Linear)
            } else {
                bilateral_filter_bgr(&roi, 2, sigma_color, 12.0)
            };
            for i in 0..roi.data.len() {
                let v = roi.data[i] as f32 * (1.0 - alpha) + filt.data[i] as f32 * alpha;
                roi.data[i] = (v + 0.5).clamp(0.0, 255.0) as u8;
            }
            frame.blit_roi(rx1, ry1, &roi);
        }
    }

    if brighten.abs() > 0.001 {
        let gamma = (1.0 - brighten * 0.35).clamp(0.55, 1.6);
        let mut lab = bgr_to_lab_f32(frame);
        for px in lab.data.chunks_exact_mut(3) {
            let yn = (px[0] / 255.0).clamp(0.0, 1.0);
            let mut y_adj = yn.powf(gamma);
            if brighten > 0.0 {
                y_adj = (y_adj + brighten * 0.06 * (1.0 - y_adj)).clamp(0.0, 1.0);
            }
            px[0] = (y_adj * 255.0).clamp(0.0, 255.0);
        }
        *frame = lab_f32_to_bgr(&lab);
    }

    if sharpness > 0.001 {
        let mut lab = bgr_to_lab_f32(frame);
        let l_chan: Vec<f32> = lab.data.iter().step_by(3).copied().collect();
        let k = gaussian_kernel_1d(7, 1.2);
        let l_blur = convolve_1d_separable(&l_chan, fw, fh, 1, &k, &k);
        let gain = sharpness * 0.65;
        for i in 0..fw * fh {
            lab.data[i * 3] = (l_chan[i] + (l_chan[i] - l_blur[i]) * gain).clamp(0.0, 255.0);
        }
        *frame = lab_f32_to_bgr(&lab);
    }
}
