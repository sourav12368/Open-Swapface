use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::detector::{make_input_value_f32_or_f16, run_session_f32};
use crate::error::{Result, SwapError};
use crate::imgproc::{
    draw_filled_ellipse, resize_bgr, resize_mask, Affine2x3, BorderMode, ImageBgr, ImageF32,
    Interpolation, MaskF32,
};
use crate::schemas::MaskMode;
use crate::vram::LoadedSession;

/// CelebAMask-HQ semantic class IDs used by BiSeNet ResNet34 / ResNet18:
/// 0=bg, 1=skin, 2=l_brow, 3=r_brow, 4=l_eye, 5=r_eye, 6=glasses, 7=l_ear, 8=r_ear,
/// 9=earring, 10=nose, 11=mouth, 12=u_lip, 13=l_lip, 14=neck, 15=necklace, 16=cloth, 17=hair, 18=hat.
pub const BISENET_SWAP_CLASSES: &[usize] = &[1, 2, 3, 4, 5, 10, 11, 12, 13];
pub const BISENET_BROW_CLASSES: &[usize] = &[2, 3];
pub const BISENET_MOUTH_CLASSES: &[usize] = &[11, 12, 13];
pub const BISENET_HAIR_ONLY: &[usize] = &[17];
pub const BISENET_SKIN_CLASSES: &[usize] = &[1, 10];
pub const BISENET_RAW_HEAD_UNION_CLASSES: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17];
pub const BISENET_CLOTH_HAT_CLASSES: &[usize] = &[14, 15, 16, 18];
pub const BISENET_CLOTH_ONLY_CLASSES: &[usize] = &[15, 16, 18];

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Single-pass semantic face, hair, head, skin, and foreground occlusion masks in `FFHQ_512` space.
#[derive(Clone, Debug)]
pub struct BisenetRegions {
    pub swap_mask: MaskF32,
    pub hair_ear_mask: MaskF32,
    pub head_mask: MaskF32,
    pub cloth_hat_mask: MaskF32,
    pub cloth_only_mask: MaskF32,
    pub raw_head_union_mask: MaskF32,
    pub hair_ratio: f32,
    pub skin_mask: Option<MaskF32>,
    pub brow_mask: Option<MaskF32>,
    pub mouth_mask: Option<MaskF32>,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

pub(crate) fn gaussian_kernel_1d_fast(ksize: usize, sigma: f32) -> Vec<f32> {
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

#[inline]
fn reflect101(idx: isize, len: usize) -> usize {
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

/// Fast `rayon`-parallel separable Gaussian blur with branchless interior loop (zero `rem_euclid` in interior).
pub(crate) fn fast_gaussian_blur_channels(
    src: &[f32],
    w: usize,
    h: usize,
    channels: usize,
    ksize: usize,
    sigma: f32,
) -> Vec<f32> {
    if w == 0 || h == 0 || channels == 0 {
        return Vec::new();
    }
    let k_n = if ksize == 0 {
        ((sigma * 6.0).round() as usize | 1).max(3)
    } else {
        ksize | 1
    };
    let kernel = gaussian_kernel_1d_fast(k_n, sigma);
    let r = kernel.len() / 2;
    let row_len = w * channels;

    let mut horiz = vec![0.0f32; h * row_len];
    horiz
        .par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * row_len..(y + 1) * row_len];
            let left_end = r.min(w);
            let right_start = w.saturating_sub(r).max(left_end);

            for x in 0..left_end {
                for c in 0..channels {
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let ix = reflect101(x as isize + ki as isize - r as isize, w);
                        acc += src_row[ix * channels + c] * kv;
                    }
                    dst_row[x * channels + c] = acc;
                }
            }

            if channels == 1 {
                for x in left_end..right_start {
                    let base = x - r;
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        acc += src_row[base + ki] * kv;
                    }
                    dst_row[x] = acc;
                }
            } else if channels == 3 {
                for x in left_end..right_start {
                    let base = (x - r) * 3;
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    let mut a2 = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let p = base + ki * 3;
                        a0 += src_row[p] * kv;
                        a1 += src_row[p + 1] * kv;
                        a2 += src_row[p + 2] * kv;
                    }
                    let d = x * 3;
                    dst_row[d] = a0;
                    dst_row[d + 1] = a1;
                    dst_row[d + 2] = a2;
                }
            } else {
                for x in left_end..right_start {
                    let base = x - r;
                    for c in 0..channels {
                        let mut acc = 0.0f32;
                        for (ki, &kv) in kernel.iter().enumerate() {
                            acc += src_row[(base + ki) * channels + c] * kv;
                        }
                        dst_row[x * channels + c] = acc;
                    }
                }
            }

            for x in right_start..w {
                for c in 0..channels {
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let ix = reflect101(x as isize + ki as isize - r as isize, w);
                        acc += src_row[ix * channels + c] * kv;
                    }
                    dst_row[x * channels + c] = acc;
                }
            }
        });

    let mut out = vec![0.0f32; h * row_len];
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, dst_row)| {
            for (kj, &kv) in kernel.iter().enumerate() {
                let iy = reflect101(y as isize + kj as isize - r as isize, h);
                let s_row = &horiz[iy * row_len..(iy + 1) * row_len];
                for i in 0..row_len {
                    dst_row[i] += s_row[i] * kv;
                }
            }
        });
    out
}

pub(crate) fn fast_gaussian_blur_mask(src: &MaskF32, ksize: usize, sigma: f32) -> MaskF32 {
    MaskF32 {
        width: src.width,
        height: src.height,
        data: fast_gaussian_blur_channels(&src.data, src.width, src.height, 1, ksize, sigma),
    }
}

/// Fast separable rectangular morphological erosion or dilation with `rayon`.
pub(crate) fn fast_morph_rect(src: &MaskF32, kw: usize, kh: usize, is_dilate: bool) -> MaskF32 {
    let w = src.width;
    let h = src.height;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let rx = (kw / 2) as isize;
    let ry = (kh / 2) as isize;
    if rx == 0 && ry == 0 {
        return src.clone();
    }

    let mut horiz = vec![0.0f32; w * h];
    horiz
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src.data[y * w..(y + 1) * w];
            for x in 0..w {
                let x0 = (x as isize - rx).max(0) as usize;
                let x1 = (x as isize + rx).min((w - 1) as isize) as usize;
                let mut acc = src_row[x0];
                if is_dilate {
                    for &v in &src_row[(x0 + 1)..=x1] {
                        if v > acc {
                            acc = v;
                        }
                    }
                } else {
                    for &v in &src_row[(x0 + 1)..=x1] {
                        if v < acc {
                            acc = v;
                        }
                    }
                }
                dst_row[x] = acc;
            }
        });

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y0 = (y as isize - ry).max(0) as usize;
            let y1 = (y as isize + ry).min((h - 1) as isize) as usize;
            dst_row.copy_from_slice(&horiz[y0 * w..(y0 + 1) * w]);
            if is_dilate {
                for yy in (y0 + 1)..=y1 {
                    let s_row = &horiz[yy * w..(yy + 1) * w];
                    for x in 0..w {
                        if s_row[x] > dst_row[x] {
                            dst_row[x] = s_row[x];
                        }
                    }
                }
            } else {
                for yy in (y0 + 1)..=y1 {
                    let s_row = &horiz[yy * w..(yy + 1) * w];
                    for x in 0..w {
                        if s_row[x] < dst_row[x] {
                            dst_row[x] = s_row[x];
                        }
                    }
                }
            }
        });

    MaskF32 {
        width: w,
        height: h,
        data: out,
    }
}

pub(crate) fn fast_morph_close_rect(src: &MaskF32, kw: usize, kh: usize) -> MaskF32 {
    let dil = fast_morph_rect(src, kw, kh, true);
    fast_morph_rect(&dil, kw, kh, false)
}

#[inline]
fn srgb_to_lin_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0.0f32; 256];
        for (i, slot) in arr.iter_mut().enumerate() {
            let v = i as f32 / 255.0;
            *slot = if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            };
        }
        arr
    })
}

#[inline]
fn lin_to_srgb_lut() -> &'static [u8; 4096] {
    static LUT: OnceLock<[u8; 4096]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = [0u8; 4096];
        for (i, slot) in arr.iter_mut().enumerate() {
            let v = i as f32 / 4095.0;
            let s = if v <= 0.0031308 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        arr
    })
}

/// Fast `rayon` OpenCV-scale `[0, 255]` D65 BGR -> `L*a*b*` using precomputed sRGB LUT + `.cbrt()`.
pub(crate) fn fast_bgr_to_lab_f32(bgr: &ImageBgr) -> ImageF32 {
    let lut = srgb_to_lin_lut();
    let n_px = bgr.width * bgr.height;
    let mut out = vec![0.0f32; n_px * 3];
    const INV_XN: f32 = 1.0 / 0.950456;
    const INV_ZN: f32 = 1.0 / 1.088754;
    const LAB_OFF: f32 = 16.0 / 116.0;

    out.par_chunks_mut(bgr.width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &bgr.data[y * bgr.width * 3..(y + 1) * bgr.width * 3];
            for x in 0..bgr.width {
                let o = x * 3;
                let lb = lut[src_row[o] as usize];
                let lg = lut[src_row[o + 1] as usize];
                let lr = lut[src_row[o + 2] as usize];

                let xr = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) * INV_XN;
                let yr = 0.212671 * lr + 0.715160 * lg + 0.072169 * lb;
                let zr = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) * INV_ZN;

                let fx = if xr > 0.008856 { xr.cbrt() } else { 7.787 * xr + LAB_OFF };
                let fy = if yr > 0.008856 { yr.cbrt() } else { 7.787 * yr + LAB_OFF };
                let fz = if zr > 0.008856 { zr.cbrt() } else { 7.787 * zr + LAB_OFF };

                let l = if yr > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * yr };
                dst_row[o] = l * 2.55;
                dst_row[o + 1] = 500.0 * (fx - fy) + 128.0;
                dst_row[o + 2] = 200.0 * (fy - fz) + 128.0;
            }
        });

    ImageF32 {
        width: bgr.width,
        height: bgr.height,
        channels: 3,
        data: out,
    }
}

/// Fast `rayon` OpenCV-scale `[0, 255]` D65 `L*a*b*` -> BGR using linear-to-sRGB LUT.
pub(crate) fn fast_lab_f32_to_bgr(lab: &ImageF32) -> ImageBgr {
    let lut = lin_to_srgb_lut();
    let n_px = lab.width * lab.height;
    let mut out = vec![0u8; n_px * 3];
    const LAB_OFF: f32 = 16.0 / 116.0;

    out.par_chunks_mut(lab.width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &lab.data[y * lab.width * 3..(y + 1) * lab.width * 3];
            for x in 0..lab.width {
                let o = x * 3;
                let l_star = src_row[o] * (100.0 / 255.0);
                let a_star = src_row[o + 1] - 128.0;
                let b_star = src_row[o + 2] - 128.0;

                let fy = (l_star + 16.0) / 116.0;
                let fx = a_star * (1.0 / 500.0) + fy;
                let fz = fy - b_star * (1.0 / 200.0);

                let fx3 = fx * fx * fx;
                let fy3 = fy * fy * fy;
                let fz3 = fz * fz * fz;

                let xr = if fx3 > 0.008856 { fx3 } else { (fx - LAB_OFF) / 7.787 };
                let yr = if l_star > 7.999625 { fy3 } else { l_star / 903.3 };
                let zr = if fz3 > 0.008856 { fz3 } else { (fz - LAB_OFF) / 7.787 };

                let x_v = xr * 0.950456;
                let y_v = yr;
                let z_v = zr * 1.088754;

                let r = (3.240479 * x_v - 1.537150 * y_v - 0.498535 * z_v).clamp(0.0, 1.0);
                let g = (-0.969256 * x_v + 1.875992 * y_v + 0.041556 * z_v).clamp(0.0, 1.0);
                let b = (0.055648 * x_v - 0.204043 * y_v + 1.057311 * z_v).clamp(0.0, 1.0);

                dst_row[o] = lut[(b * 4095.0 + 0.5) as usize];
                dst_row[o + 1] = lut[(g * 4095.0 + 0.5) as usize];
                dst_row[o + 2] = lut[(r * 4095.0 + 0.5) as usize];
            }
        });

    ImageBgr {
        width: lab.width,
        height: lab.height,
        data: out,
    }
}

#[inline]
fn sample_border_idx(idx: isize, len: usize, border: BorderMode) -> Option<usize> {
    if idx >= 0 && (idx as usize) < len {
        return Some(idx as usize);
    }
    match border {
        BorderMode::Constant(_) => None,
        BorderMode::Replicate => Some(idx.clamp(0, (len as isize) - 1) as usize),
        BorderMode::Reflect101 => Some(reflect101(idx, len)),
    }
}

/// Fast `rayon`-parallel bilinear warp affine on `ImageBgr`.
pub(crate) fn fast_warp_affine_bgr(
    src: &ImageBgr,
    affine: &Affine2x3,
    out_w: usize,
    out_h: usize,
    border: BorderMode,
) -> ImageBgr {
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(out_w, out_h);
    }
    let Some(inv) = affine.invert() else {
        return ImageBgr::zeros(out_w, out_h);
    };
    let sw = src.width;
    let sh = src.height;
    let sw_lim = (sw - 1) as f32;
    let sh_lim = (sh - 1) as f32;
    let a00 = inv.m[0][0];
    let a01 = inv.m[0][1];
    let a02 = inv.m[0][2];
    let a10 = inv.m[1][0];
    let a11 = inv.m[1][1];
    let a12 = inv.m[1][2];

    let mut out = vec![0u8; out_w * out_h * 3];
    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let yf = y as f32;
            let row_bx = a01 * yf + a02;
            let row_by = a11 * yf + a12;
            for x in 0..out_w {
                let xf = x as f32;
                let sx = a00 * xf + row_bx;
                let sy = a10 * xf + row_by;
                let o = x * 3;
                if sx >= 0.0 && sx < sw_lim && sy >= 0.0 && sy < sh_lim {
                    let x0 = sx as usize;
                    let y0 = sy as usize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let p00 = (y0 * sw + x0) * 3;
                    let p10 = p00 + 3;
                    let p01 = p00 + sw * 3;
                    let p11 = p01 + 3;
                    for c in 0..3 {
                        let v = src.data[p00 + c] as f32 * w00
                            + src.data[p10 + c] as f32 * w10
                            + src.data[p01 + c] as f32 * w01
                            + src.data[p11 + c] as f32 * w11;
                        dst_row[o + c] = (v + 0.5) as u8;
                    }
                } else {
                    let x0 = sx.floor() as isize;
                    let y0 = sy.floor() as isize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let ws = [
                        (1.0 - fx) * (1.0 - fy),
                        fx * (1.0 - fy),
                        (1.0 - fx) * fy,
                        fx * fy,
                    ];
                    let coords = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                    let mut acc = [0.0f32; 3];
                    let fill = match border {
                        BorderMode::Constant(v) => v.clamp(0.0, 255.0),
                        _ => 0.0,
                    };
                    for (k, &(ix, iy)) in coords.iter().enumerate() {
                        let w = ws[k];
                        match (sample_border_idx(ix, sw, border), sample_border_idx(iy, sh, border)) {
                            (Some(ux), Some(uy)) => {
                                let p = (uy * sw + ux) * 3;
                                acc[0] += src.data[p] as f32 * w;
                                acc[1] += src.data[p + 1] as f32 * w;
                                acc[2] += src.data[p + 2] as f32 * w;
                            }
                            _ => {
                                acc[0] += fill * w;
                                acc[1] += fill * w;
                                acc[2] += fill * w;
                            }
                        }
                    }
                    dst_row[o] = (acc[0] + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[o + 1] = (acc[1] + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[o + 2] = (acc[2] + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
    ImageBgr {
        width: out_w,
        height: out_h,
        data: out,
    }
}

/// Fast `rayon`-parallel bilinear warp affine on `MaskF32`.
pub(crate) fn fast_warp_affine_mask(
    src: &MaskF32,
    affine: &Affine2x3,
    out_w: usize,
    out_h: usize,
    border: BorderMode,
) -> MaskF32 {
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return MaskF32::zeros(out_w, out_h);
    }
    let Some(inv) = affine.invert() else {
        return MaskF32::zeros(out_w, out_h);
    };
    let sw = src.width;
    let sh = src.height;
    let sw_lim = (sw - 1) as f32;
    let sh_lim = (sh - 1) as f32;
    let a00 = inv.m[0][0];
    let a01 = inv.m[0][1];
    let a02 = inv.m[0][2];
    let a10 = inv.m[1][0];
    let a11 = inv.m[1][1];
    let a12 = inv.m[1][2];

    let mut out = vec![0.0f32; out_w * out_h];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let yf = y as f32;
            let row_bx = a01 * yf + a02;
            let row_by = a11 * yf + a12;
            for x in 0..out_w {
                let xf = x as f32;
                let sx = a00 * xf + row_bx;
                let sy = a10 * xf + row_by;
                if sx >= 0.0 && sx < sw_lim && sy >= 0.0 && sy < sh_lim {
                    let x0 = sx as usize;
                    let y0 = sy as usize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let p00 = y0 * sw + x0;
                    dst_row[x] = src.data[p00] * ((1.0 - fx) * (1.0 - fy))
                        + src.data[p00 + 1] * (fx * (1.0 - fy))
                        + src.data[p00 + sw] * ((1.0 - fx) * fy)
                        + src.data[p00 + sw + 1] * (fx * fy);
                } else {
                    let x0 = sx.floor() as isize;
                    let y0 = sy.floor() as isize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let ws = [
                        (1.0 - fx) * (1.0 - fy),
                        fx * (1.0 - fy),
                        (1.0 - fx) * fy,
                        fx * fy,
                    ];
                    let coords = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                    let fill = match border {
                        BorderMode::Constant(v) => v,
                        _ => 0.0,
                    };
                    let mut acc = 0.0f32;
                    for (k, &(ix, iy)) in coords.iter().enumerate() {
                        match (sample_border_idx(ix, sw, border), sample_border_idx(iy, sh, border)) {
                            (Some(ux), Some(uy)) => acc += src.data[uy * sw + ux] * ws[k],
                            _ => acc += fill * ws[k],
                        }
                    }
                    dst_row[x] = acc;
                }
            }
        });
    MaskF32 {
        width: out_w,
        height: out_h,
        data: out,
    }
}

/// Fast `rayon`-parallel bilinear remap on `ImageBgr`.
pub(crate) fn fast_remap_bgr(
    src: &ImageBgr,
    map_x: &[f32],
    map_y: &[f32],
    out_w: usize,
    out_h: usize,
    border: BorderMode,
) -> ImageBgr {
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(out_w, out_h);
    }
    let sw = src.width;
    let sh = src.height;
    let sw_lim = (sw - 1) as f32;
    let sh_lim = (sh - 1) as f32;
    let mut out = vec![0u8; out_w * out_h * 3];
    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let m_off = y * out_w;
            for x in 0..out_w {
                let sx = map_x[m_off + x];
                let sy = map_y[m_off + x];
                let o = x * 3;
                if sx >= 0.0 && sx < sw_lim && sy >= 0.0 && sy < sh_lim {
                    let x0 = sx as usize;
                    let y0 = sy as usize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let p00 = (y0 * sw + x0) * 3;
                    let p10 = p00 + 3;
                    let p01 = p00 + sw * 3;
                    let p11 = p01 + 3;
                    for c in 0..3 {
                        let v = src.data[p00 + c] as f32 * w00
                            + src.data[p10 + c] as f32 * w10
                            + src.data[p01 + c] as f32 * w01
                            + src.data[p11 + c] as f32 * w11;
                        dst_row[o + c] = (v + 0.5) as u8;
                    }
                } else {
                    let x0 = sx.floor() as isize;
                    let y0 = sy.floor() as isize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let ws = [
                        (1.0 - fx) * (1.0 - fy),
                        fx * (1.0 - fy),
                        (1.0 - fx) * fy,
                        fx * fy,
                    ];
                    let coords = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                    let fill = match border {
                        BorderMode::Constant(v) => v.clamp(0.0, 255.0),
                        _ => 0.0,
                    };
                    let mut acc = [0.0f32; 3];
                    for (k, &(ix, iy)) in coords.iter().enumerate() {
                        let w = ws[k];
                        match (sample_border_idx(ix, sw, border), sample_border_idx(iy, sh, border)) {
                            (Some(ux), Some(uy)) => {
                                let p = (uy * sw + ux) * 3;
                                acc[0] += src.data[p] as f32 * w;
                                acc[1] += src.data[p + 1] as f32 * w;
                                acc[2] += src.data[p + 2] as f32 * w;
                            }
                            _ => {
                                acc[0] += fill * w;
                                acc[1] += fill * w;
                                acc[2] += fill * w;
                            }
                        }
                    }
                    dst_row[o] = (acc[0] + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[o + 1] = (acc[1] + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[o + 2] = (acc[2] + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
    ImageBgr {
        width: out_w,
        height: out_h,
        data: out,
    }
}

/// Fast `rayon`-parallel bilinear remap on `MaskF32`.
pub(crate) fn fast_remap_mask(
    src: &MaskF32,
    map_x: &[f32],
    map_y: &[f32],
    out_w: usize,
    out_h: usize,
    border: BorderMode,
) -> MaskF32 {
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return MaskF32::zeros(out_w, out_h);
    }
    let sw = src.width;
    let sh = src.height;
    let sw_lim = (sw - 1) as f32;
    let sh_lim = (sh - 1) as f32;
    let mut out = vec![0.0f32; out_w * out_h];
    out.par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let m_off = y * out_w;
            for x in 0..out_w {
                let sx = map_x[m_off + x];
                let sy = map_y[m_off + x];
                if sx >= 0.0 && sx < sw_lim && sy >= 0.0 && sy < sh_lim {
                    let x0 = sx as usize;
                    let y0 = sy as usize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let p00 = y0 * sw + x0;
                    dst_row[x] = src.data[p00] * ((1.0 - fx) * (1.0 - fy))
                        + src.data[p00 + 1] * (fx * (1.0 - fy))
                        + src.data[p00 + sw] * ((1.0 - fx) * fy)
                        + src.data[p00 + sw + 1] * (fx * fy);
                } else {
                    let x0 = sx.floor() as isize;
                    let y0 = sy.floor() as isize;
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let ws = [
                        (1.0 - fx) * (1.0 - fy),
                        fx * (1.0 - fy),
                        (1.0 - fx) * fy,
                        fx * fy,
                    ];
                    let coords = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                    let fill = match border {
                        BorderMode::Constant(v) => v,
                        _ => 0.0,
                    };
                    let mut acc = 0.0f32;
                    for (k, &(ix, iy)) in coords.iter().enumerate() {
                        match (sample_border_idx(ix, sw, border), sample_border_idx(iy, sh, border)) {
                            (Some(ux), Some(uy)) => acc += src.data[uy * sw + ux] * ws[k],
                            _ => acc += fill * ws[k],
                        }
                    }
                    dst_row[x] = acc;
                }
            }
        });
    MaskF32 {
        width: out_w,
        height: out_h,
        data: out,
    }
}

/// Fast `rayon`-parallel bilinear resize for `ImageF32`.
pub(crate) fn fast_resize_f32(src: &ImageF32, out_w: usize, out_h: usize) -> ImageF32 {
    if src.width == out_w && src.height == out_h {
        return src.clone();
    }
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return ImageF32::zeros(out_w, out_h, src.channels);
    }
    let ch = src.channels;
    let sw = src.width;
    let sh = src.height;
    let sx_scale = sw as f32 / out_w as f32;
    let sy_scale = sh as f32 / out_h as f32;
    let mut out = vec![0.0f32; out_w * out_h * ch];
    out.par_chunks_mut(out_w * ch)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = (sy.floor() as usize).min(sh - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let wy0 = 1.0 - fy;
            for x in 0..out_w {
                let sx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = (sx.floor() as usize).min(sw - 1);
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - x0 as f32;
                let w00 = (1.0 - fx) * wy0;
                let w10 = fx * wy0;
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let p00 = (y0 * sw + x0) * ch;
                let p10 = (y0 * sw + x1) * ch;
                let p01 = (y1 * sw + x0) * ch;
                let p11 = (y1 * sw + x1) * ch;
                let o = x * ch;
                for c in 0..ch {
                    dst_row[o + c] = src.data[p00 + c] * w00
                        + src.data[p10 + c] * w10
                        + src.data[p01 + c] * w01
                        + src.data[p11 + c] * w11;
                }
            }
        });
    ImageF32 {
        width: out_w,
        height: out_h,
        channels: ch,
        data: out,
    }
}

/// Fast `rayon`-parallel Catmull-Rom bicubic resize for `ImageBgr`.
pub(crate) fn fast_resize_bgr_cubic(src: &ImageBgr, out_w: usize, out_h: usize) -> ImageBgr {
    if src.width == out_w && src.height == out_h {
        return src.clone();
    }
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return ImageBgr::zeros(out_w, out_h);
    }
    #[inline]
    fn cubic_weights(t: f32) -> [f32; 4] {
        let a = -0.75f32;
        let d0 = 1.0 + t;
        let d1 = t;
        let d2 = 1.0 - t;
        let d3 = 2.0 - t;
        [
            a * d0 * d0 * d0 - 5.0 * a * d0 * d0 + 8.0 * a * d0 - 4.0 * a,
            (a + 2.0) * d1 * d1 * d1 - (a + 3.0) * d1 * d1 + 1.0,
            (a + 2.0) * d2 * d2 * d2 - (a + 3.0) * d2 * d2 + 1.0,
            a * d3 * d3 * d3 - 5.0 * a * d3 * d3 + 8.0 * a * d3 - 4.0 * a,
        ]
    }
    let sw = src.width;
    let sh = src.height;
    let sx_scale = sw as f32 / out_w as f32;
    let sy_scale = sh as f32 / out_h as f32;
    let mut out = vec![0u8; out_w * out_h * 3];
    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = (y as f32 + 0.5) * sy_scale - 0.5;
            let iy0 = sy.floor() as isize;
            let wy = cubic_weights(sy - iy0 as f32);
            let ys = [
                (iy0 - 1).clamp(0, sh as isize - 1) as usize,
                iy0.clamp(0, sh as isize - 1) as usize,
                (iy0 + 1).clamp(0, sh as isize - 1) as usize,
                (iy0 + 2).clamp(0, sh as isize - 1) as usize,
            ];
            for x in 0..out_w {
                let sx = (x as f32 + 0.5) * sx_scale - 0.5;
                let ix0 = sx.floor() as isize;
                let wx = cubic_weights(sx - ix0 as f32);
                let xs = [
                    (ix0 - 1).clamp(0, sw as isize - 1) as usize,
                    ix0.clamp(0, sw as isize - 1) as usize,
                    (ix0 + 1).clamp(0, sw as isize - 1) as usize,
                    (ix0 + 2).clamp(0, sw as isize - 1) as usize,
                ];
                let mut acc = [0.0f32; 3];
                for (j, &yy) in ys.iter().enumerate() {
                    let yw = wy[j];
                    for (i, &xx) in xs.iter().enumerate() {
                        let w = yw * wx[i];
                        let p = (yy * sw + xx) * 3;
                        acc[0] += src.data[p] as f32 * w;
                        acc[1] += src.data[p + 1] as f32 * w;
                        acc[2] += src.data[p + 2] as f32 * w;
                    }
                }
                let o = x * 3;
                dst_row[o] = (acc[0] + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[o + 1] = (acc[1] + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[o + 2] = (acc[2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    ImageBgr {
        width: out_w,
        height: out_h,
        data: out,
    }
}

pub(crate) fn fast_extrapolate_border_colors(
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
    let n_px = fg_mask.data.len();
    let mut max_w = 0.0f32;
    let mut min_w = 1.0f32;
    let mut core_w = vec![0.0f32; n_px];
    let mut weighted_c = vec![0.0f32; n_px * 3];
    for (i, &m) in fg_mask.data.iter().enumerate() {
        let cw = if m > core_thresh { 1.0 } else { 0.0 };
        core_w[i] = cw;
        max_w = max_w.max(cw);
        min_w = min_w.min(cw);
        if cw > 0.0 {
            let o = i * 3;
            weighted_c[o] = crop_bgr.data[o] as f32;
            weighted_c[o + 1] = crop_bgr.data[o + 1] as f32;
            weighted_c[o + 2] = crop_bgr.data[o + 2] as f32;
        }
    }
    if max_w <= 0.0 || min_w > 0.5 {
        return crop_bgr.clone();
    }

    let k = (blur_ksize | 1).max(5);
    let (w_blur, c_blur) = if k >= 25 && crop_bgr.width >= 256 && crop_bgr.height >= 256 {
        let dw = (crop_bgr.width / 2).max(64);
        let dh = (crop_bgr.height / 2).max(64);
        let kh = (k / 2).max(5) | 1;
        let sigma_h = kh as f32 * 0.28;
        let cw_sm = fast_resize_f32(
            &ImageF32 {
                width: crop_bgr.width,
                height: crop_bgr.height,
                channels: 1,
                data: core_w,
            },
            dw,
            dh,
        );
        let wc_sm = fast_resize_f32(
            &ImageF32 {
                width: crop_bgr.width,
                height: crop_bgr.height,
                channels: 3,
                data: weighted_c,
            },
            dw,
            dh,
        );
        let wb_sm = fast_gaussian_blur_channels(&cw_sm.data, dw, dh, 1, kh, sigma_h);
        let cb_sm = fast_gaussian_blur_channels(&wc_sm.data, dw, dh, 3, kh, sigma_h);
        let wb_full = fast_resize_f32(
            &ImageF32 {
                width: dw,
                height: dh,
                channels: 1,
                data: wb_sm,
            },
            crop_bgr.width,
            crop_bgr.height,
        )
        .data;
        let cb_full = fast_resize_f32(
            &ImageF32 {
                width: dw,
                height: dh,
                channels: 3,
                data: cb_sm,
            },
            crop_bgr.width,
            crop_bgr.height,
        )
        .data;
        (wb_full, cb_full)
    } else {
        let sigma = k as f32 * 0.28;
        let wb =
            fast_gaussian_blur_channels(&core_w, crop_bgr.width, crop_bgr.height, 1, k, sigma);
        let cb =
            fast_gaussian_blur_channels(&weighted_c, crop_bgr.width, crop_bgr.height, 3, k, sigma);
        (wb, cb)
    };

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
                let wb = w_blur[m_off + x];
                let o = x * 3;
                if wb <= 1e-5 {
                    row[o] = crop_bgr.data[p_off + o];
                    row[o + 1] = crop_bgr.data[p_off + o + 1];
                    row[o + 2] = crop_bgr.data[p_off + o + 2];
                } else {
                    let ext_trust = (wb / 0.012).clamp(0.0, 1.0);
                    let eff_bw = (bw + (1.0 - bw) * (1.0 - ext_trust)).clamp(0.0, 1.0);
                    for c in 0..3 {
                        let orig = crop_bgr.data[p_off + o + c] as f32;
                        let ext = c_blur[p_off + o + c] / wb;
                        let val = orig * eff_bw + ext * (1.0 - eff_bw);
                        row[o + c] = (val + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });
    ImageBgr {
        width: crop_bgr.width,
        height: crop_bgr.height,
        data: out,
    }
}

#[inline]
fn margin_to_prob_vec(inc: &[f32], exc: &[f32], temp: f32) -> Vec<f32> {
    inc.iter()
        .zip(exc.iter())
        .map(|(&a, &b)| {
            let z = ((a - b) * temp).clamp(-16.0, 16.0);
            1.0 / (1.0 + (-z).exp())
        })
        .collect()
}

fn group_complement_max(
    logits: &[f32],
    num_c: usize,
    plane: usize,
    include: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    let mut inc_max = vec![f32::NEG_INFINITY; plane];
    let mut exc_max = vec![f32::NEG_INFINITY; plane];
    for c in 0..num_c {
        let ch_slice = &logits[c * plane..(c + 1) * plane];
        let target = if include.contains(&c) {
            &mut inc_max
        } else {
            &mut exc_max
        };
        for i in 0..plane {
            if ch_slice[i] > target[i] {
                target[i] = ch_slice[i];
            }
        }
    }
    (inc_max, exc_max)
}

fn percentile_98(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    // Sample up to ~8192 evenly spaced elements for fast O(1)-bounded 98th percentile
    let step = (vals.len() / 8192).max(1);
    let mut sample: Vec<f32> = vals.iter().step_by(step).copied().collect();
    sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((sample.len() as f32 * 0.98) as usize).min(sample.len() - 1);
    sample[idx]
}

fn adaptive_mask_ema(
    cache: &mut HashMap<u64, MaskF32>,
    track_id: u64,
    mask: &MaskF32,
    temporal_alpha: f32,
) -> MaskF32 {
    if temporal_alpha <= 0.0 {
        return mask.clone();
    }
    if let Some(prev) = cache.get(&track_id) {
        if prev.width == mask.width && prev.height == mask.height {
            let n = mask.data.len().max(1) as f32;
            let mut diff_map = Vec::with_capacity(mask.data.len());
            let mut sum_diff = 0.0f32;
            for (&m, &p) in mask.data.iter().zip(prev.data.iter()) {
                let d = (m - p).abs();
                sum_diff += d;
                diff_map.push(d);
            }
            let mean_diff = sum_diff / n;
            if mean_diff > 0.16 {
                cache.insert(track_id, mask.clone());
                return mask.clone();
            }
            let p98_diff = percentile_98(&diff_map);
            let base_a = (1.0 - temporal_alpha * 0.72).clamp(0.28, 1.0);
            let a = (base_a + (p98_diff - 0.14).max(0.0) * 0.90 + mean_diff * 2.4)
                .clamp(base_a, 1.0);
            let blended: Vec<f32> = mask
                .data
                .iter()
                .zip(prev.data.iter())
                .map(|(&m, &p)| (a * m + (1.0 - a) * p).clamp(0.0, 1.0))
                .collect();
            let out = MaskF32 {
                width: mask.width,
                height: mask.height,
                data: blended,
            };
            cache.insert(track_id, out.clone());
            return out;
        }
    }
    cache.insert(track_id, mask.clone());
    mask.clone()
}

/// Build smooth `[0, 1]` elliptical base mask covering forehead-to-chin cleanly.
pub fn build_elliptical_mask(size: usize, feather: f32) -> MaskF32 {
    let mut mask = MaskF32::zeros(size, size);
    if size == 0 {
        return mask;
    }
    let sz = size as f32;
    draw_filled_ellipse(&mut mask, sz * 0.5, sz * 0.52, sz * 0.47, sz * 0.50, 1.0);
    let f = feather.clamp(0.0, 1.0);
    if f > 0.01 {
        let k = ((sz * (0.04 + f * 0.22)).round() as usize).max(3) | 1;
        mask = fast_gaussian_blur_mask(&mask, k, 0.0);
    }
    mask.zero_border(2);
    mask.clamp_01();
    mask
}

/// Soft `[0, 1]` mask over mouth region from 5-pt mouth corners.
pub fn build_mouth_preserve_mask(aligned_kps5: &[[f32; 2]; 5], size: usize) -> MaskF32 {
    let mut mask = MaskF32::zeros(size, size);
    let lm = aligned_kps5[3];
    let rm = aligned_kps5[4];
    let cx = (lm[0] + rm[0]) * 0.5;
    let cy = (lm[1] + rm[1]) * 0.5;
    let mouth_w = (rm[0] - lm[0]).hypot(rm[1] - lm[1]).max(8.0);
    let ax = (mouth_w * 0.65).max(4.0);
    let ay = (mouth_w * 0.38).max(3.0);
    draw_filled_ellipse(&mut mask, cx, cy, ax, ay, 1.0);
    let k = ((size as f32 * 0.08).round() as usize).max(3) | 1;
    let mut blurred = fast_gaussian_blur_mask(&mask, k, 0.0);
    blurred.clamp_01();
    blurred
}

/// Soft `[0, 1]` mask above left/right eye centers when BiSeNet is unavailable.
pub fn build_eyebrow_preserve_mask(aligned_kps5: &[[f32; 2]; 5], size: usize) -> MaskF32 {
    let mut mask = MaskF32::zeros(size, size);
    let le = aligned_kps5[0];
    let re = aligned_kps5[1];
    let eye_dist = (re[0] - le[0]).hypot(re[1] - le[1]).max(8.0);
    let ax = (eye_dist * 0.22).max(4.0);
    let ay = (eye_dist * 0.09).max(3.0);
    let offset_y = eye_dist * 0.18;
    for pt in [le, re] {
        draw_filled_ellipse(&mut mask, pt[0], pt[1] - offset_y, ax, ay, 1.0);
    }
    let k = ((size as f32 * 0.06).round() as usize).max(3) | 1;
    let mut blurred = fast_gaussian_blur_mask(&mask, k, 0.0);
    blurred.clamp_01();
    blurred
}

/// Project `ArcFace_256` XSeg mask into `FFHQ_512` space strictly for foreground hand/mic occlusion
/// gating during hair compositing (`1.0` = visible hair, `0.0` = foreground occluder).
pub fn project_xseg_to_ffhq_occlusion(
    xseg_arcface: &MaskF32,
    m_arcface: &Affine2x3,
    m_ffhq: &Affine2x3,
    target_face_mask_512: Option<&MaskF32>,
    target_kps68_ffhq: Option<&[[f32; 2]]>,
) -> Option<MaskF32> {
    let m_arc_inv = m_arcface.invert()?;
    let m_x2ffhq = m_ffhq.compose(&m_arc_inv);
    let mut xseg_512 = fast_warp_affine_mask(
        xseg_arcface,
        &m_x2ffhq,
        512,
        512,
        BorderMode::Constant(1.0),
    );
    xseg_512.clamp_01();

    let tgt_swap = target_face_mask_512?;
    let bin_swap = MaskF32 {
        width: tgt_swap.width,
        height: tgt_swap.height,
        data: tgt_swap
            .data
            .iter()
            .map(|&v| if v > 0.45 { 1.0 } else { 0.0 })
            .collect(),
    };
    let mut core_face = fast_morph_rect(&bin_swap, 13, 13, false);
    let brow_top = target_kps68_ffhq
        .filter(|k| k.len() >= 27)
        .map(|k| {
            k[17..27]
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                - 12.0
        })
        .unwrap_or(185.0);
    let cut_y = (brow_top.round() as usize).clamp(120, 260).min(core_face.height);
    for y in 0..cut_y {
        core_face.data[y * core_face.width..(y + 1) * core_face.width].fill(0.0);
    }

    let mut fg_occ_count = 0usize;
    let mut fg_occ = MaskF32::zeros(512, 512);
    for i in 0..fg_occ.data.len() {
        let v = (core_face.data[i] * (1.0 - xseg_512.data[i])).clamp(0.0, 1.0);
        fg_occ.data[i] = v;
        if v > 0.45 {
            fg_occ_count += 1;
        }
    }
    if fg_occ_count <= 64 {
        return None;
    }

    let fg_dil = fast_morph_rect(&fg_occ, 9, 9, true);
    let fg_blur = fast_gaussian_blur_mask(&fg_dil, 7, 0.0);
    let mut occ = MaskF32::zeros(512, 512);
    for i in 0..occ.data.len() {
        occ.data[i] = (1.0 - fg_blur.data[i]).clamp(0.0, 1.0);
    }
    Some(occ)
}

/// Verify and fuse `hyperswap_1a_256` learned `mask` `[1, 1, 256, 256]` into `[0, 1]` crop space.
/// Returns `Some(verified_mask)` when core mean `> 0.35` (valid positive foreground mask).
pub fn verify_hyperswap_mask(
    raw_mask: &[f32],
    mask_w: usize,
    mask_h: usize,
    target_size: usize,
) -> Option<MaskF32> {
    if raw_mask.len() < mask_w * mask_h || mask_w == 0 || mask_h == 0 {
        return None;
    }
    let slice = &raw_mask[..mask_w * mask_h];
    let mut r_min = f32::INFINITY;
    let mut r_max = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            r_min = r_min.min(v);
            r_max = r_max.max(v);
        }
    }
    if !r_min.is_finite() || !r_max.is_finite() {
        return None;
    }
    let need_sigmoid = r_min < -0.05 || r_max > 1.05;
    let data: Vec<f32> = slice
        .iter()
        .map(|&v| {
            let fv = if v.is_finite() { v } else { 0.0 };
            if need_sigmoid {
                sigmoid_f32(fv).clamp(0.0, 1.0)
            } else {
                fv.clamp(0.0, 1.0)
            }
        })
        .collect();

    let mut mask = MaskF32 {
        width: mask_w,
        height: mask_h,
        data,
    };
    if mask_w != target_size || mask_h != target_size {
        mask = resize_mask(&mask, target_size, target_size);
    }
    mask.clamp_01();

    // Verify core mean > 0.35 inside central face core [0.30..0.70, 0.30..0.70]
    let y0 = (target_size as f32 * 0.30) as usize;
    let y1 = (target_size as f32 * 0.70) as usize;
    let x0 = (target_size as f32 * 0.30) as usize;
    let x1 = (target_size as f32 * 0.70) as usize;
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += mask.data[y * target_size + x];
            cnt += 1;
        }
    }
    let core_mean = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
    if core_mean > 0.35 {
        Some(mask)
    } else {
        None
    }
}

/// Fuses XSeg occlusion (`ArcFace_256`), single-pass BiSeNet semantic parsing (`FFHQ_512`),
/// verified `hyperswap` learned mask, and elliptical feathering — keyed strictly by `track_id: u64`.
#[derive(Debug, Default)]
pub struct FaceMasker {
    prev_masks: HashMap<u64, MaskF32>,
    prev_xseg_masks: HashMap<u64, MaskF32>,
    prev_bisenet_regions: HashMap<u64, BisenetRegions>,
}

impl FaceMasker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_temporal(&mut self) {
        self.prev_masks.clear();
        self.prev_xseg_masks.clear();
        self.prev_bisenet_regions.clear();
    }

    /// Scene-cut-safe temporal EMA across BiSeNet semantic region masks keyed by persistent `track_id`.
    pub fn smooth_bisenet_regions(
        &mut self,
        regions: &BisenetRegions,
        track_id: Option<u64>,
        temporal_alpha: f32,
    ) -> BisenetRegions {
        let Some(tid) = track_id else {
            return regions.clone();
        };
        if temporal_alpha <= 0.0 {
            return regions.clone();
        }
        let Some(prev) = self.prev_bisenet_regions.get_mut(&tid) else {
            self.prev_bisenet_regions.insert(tid, regions.clone());
            return regions.clone();
        };
        if prev.head_mask.width != regions.head_mask.width
            || prev.head_mask.height != regions.head_mask.height
        {
            *prev = regions.clone();
            return regions.clone();
        }

        let n = regions.head_mask.data.len().max(1) as f32;
        let head_mean_diff = regions
            .head_mask
            .data
            .iter()
            .zip(prev.head_mask.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / n;
        if head_mean_diff > 0.16 {
            *prev = regions.clone();
            return regions.clone();
        }

        let base_a = (1.0 - temporal_alpha * 0.70).clamp(0.30, 1.0);
        let smooth_m = |curr: &MaskF32, old: &mut MaskF32| -> MaskF32 {
            let mut diffs = Vec::with_capacity(curr.data.len());
            let mut sum_d = 0.0f32;
            for (&c, &p) in curr.data.iter().zip(old.data.iter()) {
                let d = (c - p).abs();
                sum_d += d;
                diffs.push(d);
            }
            let mean_d = sum_d / curr.data.len().max(1) as f32;
            let p98_d = percentile_98(&diffs);
            let a = (base_a + (p98_d - 0.15).max(0.0) * 0.85 + mean_d * 2.2).clamp(base_a, 1.0);
            let out = MaskF32 {
                width: curr.width,
                height: curr.height,
                data: curr
                    .data
                    .iter()
                    .zip(old.data.iter())
                    .map(|(&c, &p)| (a * c + (1.0 - a) * p).clamp(0.0, 1.0))
                    .collect(),
            };
            *old = out.clone();
            out
        };

        let s_swap = smooth_m(&regions.swap_mask, &mut prev.swap_mask);
        let s_hair = smooth_m(&regions.hair_ear_mask, &mut prev.hair_ear_mask);
        let s_head = smooth_m(&regions.head_mask, &mut prev.head_mask);
        let s_cloth_hat = smooth_m(&regions.cloth_hat_mask, &mut prev.cloth_hat_mask);
        let s_cloth_only = smooth_m(&regions.cloth_only_mask, &mut prev.cloth_only_mask);
        let s_raw_head = smooth_m(&regions.raw_head_union_mask, &mut prev.raw_head_union_mask);
        let s_skin = match (&regions.skin_mask, &mut prev.skin_mask) {
            (Some(c), Some(p)) => Some(smooth_m(c, p)),
            (Some(c), None) => {
                prev.skin_mask = Some(c.clone());
                Some(c.clone())
            }
            _ => None,
        };
        let s_brow = match (&regions.brow_mask, &mut prev.brow_mask) {
            (Some(c), Some(p)) => Some(smooth_m(c, p)),
            (Some(c), None) => {
                prev.brow_mask = Some(c.clone());
                Some(c.clone())
            }
            _ => None,
        };
        let s_mouth = match (&regions.mouth_mask, &mut prev.mouth_mask) {
            (Some(c), Some(p)) => Some(smooth_m(c, p)),
            (Some(c), None) => {
                prev.mouth_mask = Some(c.clone());
                Some(c.clone())
            }
            _ => None,
        };

        let hair_cnt = s_hair.data.iter().filter(|&&v| v > 0.45).count();
        let hair_ratio = hair_cnt as f32 / s_hair.data.len().max(1) as f32;
        prev.hair_ratio = hair_ratio;

        BisenetRegions {
            swap_mask: s_swap,
            hair_ear_mask: s_hair,
            head_mask: s_head,
            cloth_hat_mask: s_cloth_hat,
            cloth_only_mask: s_cloth_only,
            raw_head_union_mask: s_raw_head,
            hair_ratio,
            skin_mask: s_skin,
            brow_mask: s_brow,
            mouth_mask: s_mouth,
        }
    }

    /// Run `xseg_3` (`NHWC [B,256,256,3] BGR [0,1]` or NCHW) in `ArcFace_256` crop space.
    pub fn predict_xseg_mask(
        &self,
        loaded: &LoadedSession,
        target_crop_bgr: &ImageBgr,
    ) -> Result<MaskF32> {
        let inp_meta = loaded
            .primary_input()
            .ok_or_else(|| SwapError::Inference("XSeg model missing input".into()))?;
        let is_nhwc = inp_meta.shape.len() == 4 && inp_meta.shape[3] == 3;
        let size = if inp_meta.shape.len() == 4 {
            let d = if is_nhwc {
                inp_meta.shape[1]
            } else {
                inp_meta.shape[2]
            };
            if d > 0 { d as usize } else { 256 }
        } else {
            256
        };

        let resized = if target_crop_bgr.width == size && target_crop_bgr.height == size {
            std::borrow::Cow::Borrowed(target_crop_bgr)
        } else {
            std::borrow::Cow::Owned(resize_bgr(target_crop_bgr, size, size, Interpolation::Linear))
        };

        let swap_rb = loaded
            .model
            .preprocess
            .get("color_space")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("rgb"))
            .unwrap_or(false);

        let inv_255 = 1.0f32 / 255.0;
        let plane = size * size;
        let (shape, tensor_data) = if is_nhwc {
            let mut nhwc = Vec::with_capacity(plane * 3);
            for px in resized.data.chunks_exact(3) {
                if swap_rb {
                    nhwc.push(px[2] as f32 * inv_255);
                    nhwc.push(px[1] as f32 * inv_255);
                    nhwc.push(px[0] as f32 * inv_255);
                } else {
                    nhwc.push(px[0] as f32 * inv_255);
                    nhwc.push(px[1] as f32 * inv_255);
                    nhwc.push(px[2] as f32 * inv_255);
                }
            }
            (vec![1, size, size, 3], nhwc)
        } else {
            let mut nchw = vec![0.0f32; 3 * plane];
            let (c0, rest) = nchw.split_at_mut(plane);
            let (c1, c2) = rest.split_at_mut(plane);
            for (i, px) in resized.data.chunks_exact(3).enumerate() {
                if swap_rb {
                    c0[i] = px[2] as f32 * inv_255;
                    c1[i] = px[1] as f32 * inv_255;
                    c2[i] = px[0] as f32 * inv_255;
                } else {
                    c0[i] = px[0] as f32 * inv_255;
                    c1[i] = px[1] as f32 * inv_255;
                    c2[i] = px[2] as f32 * inv_255;
                }
            }
            (vec![1, 3, size, size], nchw)
        };

        let inp_val = make_input_value_f32_or_f16(&shape, tensor_data, inp_meta.elem_type)?;
        let outputs = {
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            run_session_f32(&mut sess, vec![(inp_meta.name.clone(), inp_val)])?
        };
        let (out_shape, out_data) = &outputs[0];
        let (mh, mw) = match out_shape.as_slice() {
            [1, h, w, 1] => (*h, *w),
            [1, 1, h, w] => (*h, *w),
            [1, h, w] => (*h, *w),
            [h, w] => (*h, *w),
            _ => (size, size),
        };
        let n_px = (mh * mw).min(out_data.len());
        let mut r_min = f32::INFINITY;
        let mut r_max = f32::NEG_INFINITY;
        for &v in &out_data[..n_px] {
            if v.is_finite() {
                r_min = r_min.min(v);
                r_max = r_max.max(v);
            }
        }
        let need_sigmoid = r_min < -0.05 || r_max > 1.05;
        let raw_mask = MaskF32 {
            width: mw,
            height: mh,
            data: out_data[..n_px]
                .iter()
                .map(|&v| {
                    let fv = if v.is_finite() { v } else { 0.0 };
                    if need_sigmoid {
                        sigmoid_f32(fv).clamp(0.0, 1.0)
                    } else {
                        fv.clamp(0.0, 1.0)
                    }
                })
                .collect(),
        };

        let mut mask = if raw_mask.width != target_crop_bgr.width
            || raw_mask.height != target_crop_bgr.height
        {
            resize_mask(&raw_mask, target_crop_bgr.width, target_crop_bgr.height)
        } else {
            raw_mask
        };
        mask = fast_morph_close_rect(&mask, 5, 5);
        let k = ((mask.height as f32 * 0.04).round() as usize).max(3) | 1;
        let mut blurred = fast_gaussian_blur_mask(&mask, k, 0.0);
        blurred.clamp_01();
        Ok(blurred)
    }

    /// Run single-pass `bisenet_resnet_34` (`output [0]` only) and return semantic regions in crop space.
    pub fn predict_bisenet_regions(
        &self,
        loaded: &LoadedSession,
        crop_512_bgr: &ImageBgr,
    ) -> Result<BisenetRegions> {
        let inp_meta = loaded
            .primary_input()
            .ok_or_else(|| SwapError::Inference("BiSeNet model missing input".into()))?;
        let size = if inp_meta.shape.len() == 4 && inp_meta.shape[2] > 0 {
            inp_meta.shape[2] as usize
        } else {
            512
        };

        let resized = if crop_512_bgr.width == size && crop_512_bgr.height == size {
            std::borrow::Cow::Borrowed(crop_512_bgr)
        } else {
            std::borrow::Cow::Owned(resize_bgr(crop_512_bgr, size, size, Interpolation::Linear))
        };

        let plane = size * size;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let s_r = 1.0 / (255.0 * IMAGENET_STD[0]);
        let s_g = 1.0 / (255.0 * IMAGENET_STD[1]);
        let s_b = 1.0 / (255.0 * IMAGENET_STD[2]);
        let b_r = -IMAGENET_MEAN[0] / IMAGENET_STD[0];
        let b_g = -IMAGENET_MEAN[1] / IMAGENET_STD[1];
        let b_b = -IMAGENET_MEAN[2] / IMAGENET_STD[2];

        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            c0[i] = px[2] as f32 * s_r + b_r;
            c1[i] = px[1] as f32 * s_g + b_g;
            c2[i] = px[0] as f32 * s_b + b_b;
        }

        let mut pl = crate::profiling::StageLap::new();
        pl.lap("prep");
        let inp_val = make_input_value_f32_or_f16(&[1, 3, size, size], nchw, inp_meta.elem_type)?;
        let (out_shape, out_data) = {
            let out0_name = loaded
                .outputs
                .first()
                .map(|o| o.name.as_str())
                .unwrap_or("output");
            let opts = ort::session::RunOptions::new()?
                .with_outputs(ort::session::OutputSelector::no_default().with(out0_name));
            let mut sess = loaded.session.lock().expect("session lock poisoned");
            // Only compute/extract output [0] (main segmentation head), skipping auxiliary outputs [1, 2]
            let outputs = sess.run_with_options(vec![(inp_meta.name.clone(), inp_val)], &opts)?;
            crate::detector::extract_tensor_f32(&outputs[0])?
        };
        pl.lap("infer");

        let (num_c, lh, lw, is_nhwc) = match out_shape.as_slice() {
            [1, c, h, w] if *c <= 32 => (*c, *h, *w, false),
            [1, h, w, c] if *c <= 32 => (*c, *h, *w, true),
            [c, h, w] if *c <= 32 => (*c, *h, *w, false),
            _ => (19, size, size, false),
        };
        let logits_plane = lh * lw;
        let chw: Vec<f32> = if is_nhwc {
            let mut tmp = vec![0.0f32; num_c * logits_plane];
            for y in 0..lh {
                for x in 0..lw {
                    let s_off = (y * lw + x) * num_c;
                    let d_off = y * lw + x;
                    for c in 0..num_c {
                        tmp[c * logits_plane + d_off] = out_data[s_off + c];
                    }
                }
            }
            tmp
        } else {
            out_data
        };

        let out_w = crop_512_bgr.width;
        let out_h = crop_512_bgr.height;

        // Downsample 512x512 logits -> 256x256 (2x2 box average) for 4x faster CPU post-processing
        let (work_lw, work_lh, work_chw) = if lh >= 512 && lw >= 512 && num_c >= 19 {
            let wl = lw / 2;
            let wh = lh / 2;
            let wplane = wl * wh;
            let mut pooled = vec![0.0f32; num_c * wplane];
            pooled
                .par_chunks_mut(wplane)
                .enumerate()
                .for_each(|(c, dst_plane)| {
                    let src_plane = &chw[c * logits_plane..(c + 1) * logits_plane];
                    for y in 0..wh {
                        let r0 = &src_plane[(y * 2) * lw..(y * 2 + 1) * lw];
                        let r1 = &src_plane[(y * 2 + 1) * lw..(y * 2 + 2) * lw];
                        let drow = &mut dst_plane[y * wl..(y + 1) * wl];
                        for x in 0..wl {
                            let sx = x * 2;
                            drow[x] = 0.25 * (r0[sx] + r0[sx + 1] + r1[sx] + r1[sx + 1]);
                        }
                    }
                });
            (wl, wh, std::borrow::Cow::Owned(pooled))
        } else {
            (lw, lh, std::borrow::Cow::Borrowed(&chw))
        };
        let work_plane = work_lw * work_lh;

        let make_prob_single = |classes: &[usize], temp: f32| -> MaskF32 {
            let (inc, exc) = group_complement_max(&work_chw, num_c, work_plane, classes);
            MaskF32 {
                width: work_lw,
                height: work_lh,
                data: margin_to_prob_vec(&inc, &exc, temp),
            }
        };

        let (
            swap_prob,
            skin_prob,
            brow_prob,
            mouth_prob,
            mut hair_only,
            ear_earring_prob,
            raw_head_prob,
            cloth_hat_prob,
            cloth_only_prob,
        ) = if num_c >= 19 {
            // Single parallel cache-friendly pass over all 19 logits per pixel
            let mut sw = vec![0.0f32; work_plane];
            let mut sk = vec![0.0f32; work_plane];
            let mut br = vec![0.0f32; work_plane];
            let mut mo = vec![0.0f32; work_plane];
            let mut hr = vec![0.0f32; work_plane];
            let mut ee = vec![0.0f32; work_plane];
            let mut rh = vec![0.0f32; work_plane];
            let mut ch = vec![0.0f32; work_plane];
            let mut co = vec![0.0f32; work_plane];

            sw.par_iter_mut()
                .zip(sk.par_iter_mut())
                .zip(br.par_iter_mut())
                .zip(mo.par_iter_mut())
                .zip(hr.par_iter_mut())
                .zip(ee.par_iter_mut())
                .zip(rh.par_iter_mut())
                .zip(ch.par_iter_mut())
                .zip(co.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((((((((s_w, s_k), b_r), m_o), h_r), e_e), r_h), c_h), c_o))| {
                    let c0 = work_chw[i];
                    let c1 = work_chw[work_plane + i];
                    let c2 = work_chw[2 * work_plane + i];
                    let c3 = work_chw[3 * work_plane + i];
                    let c4 = work_chw[4 * work_plane + i];
                    let c5 = work_chw[5 * work_plane + i];
                    let c6 = work_chw[6 * work_plane + i];
                    let c7 = work_chw[7 * work_plane + i];
                    let c8 = work_chw[8 * work_plane + i];
                    let c9 = work_chw[9 * work_plane + i];
                    let c10 = work_chw[10 * work_plane + i];
                    let c11 = work_chw[11 * work_plane + i];
                    let c12 = work_chw[12 * work_plane + i];
                    let c13 = work_chw[13 * work_plane + i];
                    let c14 = work_chw[14 * work_plane + i];
                    let c15 = work_chw[15 * work_plane + i];
                    let c16 = work_chw[16 * work_plane + i];
                    let c17 = work_chw[17 * work_plane + i];
                    let c18 = work_chw[18 * work_plane + i];

                    let brow_inc = c2.max(c3);
                    let eye_inc = c4.max(c5);
                    let ear_inc = c7.max(c8);
                    let ear_ring_inc = ear_inc.max(c9);
                    let mouth_inc = c11.max(c12).max(c13);
                    let skin_inc = c1.max(c10);
                    let cloth_only_inc = c15.max(c16).max(c18);
                    let cloth_hat_inc = cloth_only_inc.max(c14);
                    let bg_misc = c0.max(c6).max(c9);

                    let swap_inc = skin_inc.max(brow_inc).max(eye_inc).max(mouth_inc);
                    let swap_exc = bg_misc.max(ear_inc).max(cloth_hat_inc).max(c17);
                    *s_w = sigmoid_f32((swap_inc - swap_exc) * 2.6);

                    let skin_exc = bg_misc.max(brow_inc).max(eye_inc).max(ear_inc).max(mouth_inc).max(cloth_hat_inc).max(c17);
                    *s_k = sigmoid_f32((skin_inc - skin_exc) * 2.6);

                    let brow_exc = bg_misc.max(skin_inc).max(eye_inc).max(ear_inc).max(mouth_inc).max(cloth_hat_inc).max(c17);
                    *b_r = sigmoid_f32((brow_inc - brow_exc) * 2.6);

                    let mouth_exc = bg_misc.max(skin_inc).max(brow_inc).max(eye_inc).max(ear_inc).max(cloth_hat_inc).max(c17);
                    *m_o = sigmoid_f32((mouth_inc - mouth_exc) * 2.6);

                    let hair_exc = swap_inc.max(bg_misc).max(ear_inc).max(cloth_hat_inc);
                    *h_r = sigmoid_f32((c17 - hair_exc) * 2.4);

                    let ear_ring_exc = c0.max(c6).max(swap_inc).max(cloth_hat_inc).max(c17);
                    *e_e = sigmoid_f32((ear_ring_inc - ear_ring_exc) * 2.6);

                    let rh_inc = swap_inc.max(ear_inc).max(c17);
                    let rh_exc = bg_misc.max(cloth_hat_inc);
                    *r_h = sigmoid_f32((rh_inc - rh_exc) * 2.5);

                    let ch_exc = swap_inc.max(bg_misc).max(ear_inc).max(c17);
                    *c_h = sigmoid_f32((cloth_hat_inc - ch_exc) * 2.5);

                    let co_exc = swap_inc.max(bg_misc).max(ear_inc).max(c14).max(c17);
                    *c_o = sigmoid_f32((cloth_only_inc - co_exc) * 2.5);
                });
            (
                MaskF32 { width: work_lw, height: work_lh, data: sw },
                MaskF32 { width: work_lw, height: work_lh, data: sk },
                MaskF32 { width: work_lw, height: work_lh, data: br },
                MaskF32 { width: work_lw, height: work_lh, data: mo },
                MaskF32 { width: work_lw, height: work_lh, data: hr },
                MaskF32 { width: work_lw, height: work_lh, data: ee },
                MaskF32 { width: work_lw, height: work_lh, data: rh },
                MaskF32 { width: work_lw, height: work_lh, data: ch },
                MaskF32 { width: work_lw, height: work_lh, data: co },
            )
        } else {
            (
                make_prob_single(BISENET_SWAP_CLASSES, 2.6),
                make_prob_single(BISENET_SKIN_CLASSES, 2.6),
                make_prob_single(BISENET_BROW_CLASSES, 2.6),
                make_prob_single(BISENET_MOUTH_CLASSES, 2.6),
                if num_c > 17 {
                    make_prob_single(BISENET_HAIR_ONLY, 2.4)
                } else {
                    MaskF32::zeros(work_lw, work_lh)
                },
                if num_c > 9 {
                    make_prob_single(&[7, 8, 9], 2.6)
                } else {
                    MaskF32::zeros(work_lw, work_lh)
                },
                make_prob_single(BISENET_RAW_HEAD_UNION_CLASSES, 2.5),
                make_prob_single(BISENET_CLOTH_HAT_CLASSES, 2.5),
                make_prob_single(BISENET_CLOTH_ONLY_CLASSES, 2.5),
            )
        };

        // Dilate ear + earring mask ([7, 8, 9]) and subtract cleanly from hair_only (c17)
        // so source hoop earrings never bleed into hair_ear_mask / hair_mask_512.
        let ear_bin = MaskF32 {
            width: ear_earring_prob.width,
            height: ear_earring_prob.height,
            data: ear_earring_prob
                .data
                .iter()
                .map(|&v| if v > 0.25 { 1.0 } else { 0.0 })
                .collect(),
        };
        let ear_dil_k = ((work_lh as f32 * 0.035).round() as usize).clamp(7, 13) | 1;
        let ear_dil = fast_gaussian_blur_mask(
            &fast_morph_rect(&ear_bin, ear_dil_k, ear_dil_k, true),
            5,
            0.0,
        );
        for (h, &e) in hair_only.data.iter_mut().zip(ear_dil.data.iter()) {
            *h = (*h * (1.0 - (e * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        }

        let hair_cnt = hair_only.data.iter().filter(|&&v| v > 0.48).count();
        let hair_ratio = hair_cnt as f32 / hair_only.data.len().max(1) as f32;

        // Single-threaded L2-cache-resident helpers so independent BiSeNet masks run in parallel
        // with one rayon barrier instead of 50+ barriers.
        let blur_1ch_st = |src: &MaskF32, ksize: usize| -> MaskF32 {
            let (w, h) = (src.width, src.height);
            if w == 0 || h == 0 {
                return src.clone();
            }
            let k_n = ksize | 1;
            let kernel = gaussian_kernel_1d_fast(k_n, 0.0);
            let r = kernel.len() / 2;
            let left_end = r.min(w);
            let right_start = w.saturating_sub(r).max(left_end);
            let mut horiz = vec![0.0f32; w * h];
            for y in 0..h {
                let srow = &src.data[y * w..(y + 1) * w];
                let drow = &mut horiz[y * w..(y + 1) * w];
                for x in 0..left_end {
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        acc += srow[reflect101(x as isize + ki as isize - r as isize, w)] * kv;
                    }
                    drow[x] = acc;
                }
                for x in left_end..right_start {
                    let base = x - r;
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        acc += srow[base + ki] * kv;
                    }
                    drow[x] = acc;
                }
                for x in right_start..w {
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        acc += srow[reflect101(x as isize + ki as isize - r as isize, w)] * kv;
                    }
                    drow[x] = acc;
                }
            }
            let mut out = vec![0.0f32; w * h];
            for y in 0..h {
                let drow = &mut out[y * w..(y + 1) * w];
                for (kj, &kv) in kernel.iter().enumerate() {
                    let iy = reflect101(y as isize + kj as isize - r as isize, h);
                    let srow = &horiz[iy * w..(iy + 1) * w];
                    for x in 0..w {
                        drow[x] += srow[x] * kv;
                    }
                }
            }
            MaskF32 {
                width: w,
                height: h,
                data: out,
            }
        };

        let morph_rect_st = |src: &MaskF32, kw: usize, kh: usize, is_dilate: bool| -> MaskF32 {
            let (w, h) = (src.width, src.height);
            let rx = (kw / 2) as isize;
            let ry = (kh / 2) as isize;
            if w == 0 || h == 0 || (rx == 0 && ry == 0) {
                return src.clone();
            }
            let mut horiz = vec![0.0f32; w * h];
            for y in 0..h {
                let srow = &src.data[y * w..(y + 1) * w];
                let drow = &mut horiz[y * w..(y + 1) * w];
                for x in 0..w {
                    let x0 = (x as isize - rx).max(0) as usize;
                    let x1 = (x as isize + rx).min((w - 1) as isize) as usize;
                    let mut acc = srow[x0];
                    if is_dilate {
                        for &v in &srow[(x0 + 1)..=x1] {
                            if v > acc { acc = v; }
                        }
                    } else {
                        for &v in &srow[(x0 + 1)..=x1] {
                            if v < acc { acc = v; }
                        }
                    }
                    drow[x] = acc;
                }
            }
            let mut out = vec![0.0f32; w * h];
            for y in 0..h {
                let y0 = (y as isize - ry).max(0) as usize;
                let y1 = (y as isize + ry).min((h - 1) as isize) as usize;
                let drow = &mut out[y * w..(y + 1) * w];
                drow.copy_from_slice(&horiz[y0 * w..(y0 + 1) * w]);
                if is_dilate {
                    for yy in (y0 + 1)..=y1 {
                        let srow = &horiz[yy * w..(yy + 1) * w];
                        for x in 0..w {
                            if srow[x] > drow[x] { drow[x] = srow[x]; }
                        }
                    }
                } else {
                    for yy in (y0 + 1)..=y1 {
                        let srow = &horiz[yy * w..(yy + 1) * w];
                        for x in 0..w {
                            if srow[x] < drow[x] { drow[x] = srow[x]; }
                        }
                    }
                }
            }
            MaskF32 {
                width: w,
                height: h,
                data: out,
            }
        };

        // Run morph close + fast blur at 256x256 when out_h >= 512, then upsample smoothly once.
        let prep_closed_st = |m: MaskF32, blur_frac: f32, dilate_after: usize| -> MaskF32 {
            let work_w = if out_w >= 512 { 256 } else { out_w };
            let work_h = if out_h >= 512 { 256 } else { out_h };
            let m_work = if m.width != work_w || m.height != work_h {
                resize_mask(&m, work_w, work_h)
            } else {
                m
            };
            let dil = morph_rect_st(&m_work, 3, 3, true);
            let closed = morph_rect_st(&dil, 3, 3, false);
            let k = ((work_h as f32 * blur_frac).round() as usize).max(3) | 1;
            let mut b = blur_1ch_st(&closed, k);
            b.clamp_01();
            // Dilate raw_head_union directly at work resolution to avoid a 512->256->512 roundtrip.
            if dilate_after > 1 {
                b = morph_rect_st(&b, dilate_after, dilate_after, true);
            }
            if b.width != out_w || b.height != out_h {
                let mut up = resize_mask(&b, out_w, out_h);
                up.clamp_01();
                up
            } else {
                b
            }
        };

        let prep_eroded_hair_st = |m: MaskF32| -> MaskF32 {
            let eroded = morph_rect_st(&m, 3, 3, false);
            let k = ((m.height as f32 * 0.012).round() as usize).clamp(3, 7) | 1;
            let mut b = blur_1ch_st(&eroded, k);
            b.clamp_01();
            if b.width != out_w || b.height != out_h {
                let mut up = resize_mask(&b, out_w, out_h);
                up.clamp_01();
                up
            } else {
                b
            }
        };

        let ((clean_swap, clean_skin), (clean_brow, clean_mouth), (eroded_hair, raw_head_union_mask), (cloth_hat_mask, cloth_only_mask)) = {
            let ((a, b), (c, d)) = rayon::join(
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || prep_closed_st(swap_prob, 0.02, 0),
                                || prep_closed_st(skin_prob, 0.016, 0),
                            )
                        },
                        || {
                            rayon::join(
                                || prep_closed_st(brow_prob, 0.015, 0),
                                || prep_closed_st(mouth_prob, 0.015, 0),
                            )
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || prep_eroded_hair_st(hair_only),
                                || prep_closed_st(raw_head_prob, 0.015, 5),
                            )
                        },
                        || {
                            rayon::join(
                                || prep_closed_st(cloth_hat_prob, 0.02, 0),
                                || prep_closed_st(cloth_only_prob, 0.02, 0),
                            )
                        },
                    )
                },
            );
            (a, b, c, d)
        };

        let mut head_mask = MaskF32 {
            width: out_w,
            height: out_h,
            data: clean_swap
                .data
                .iter()
                .zip(eroded_hair.data.iter())
                .map(|(&s, &h)| s.max(h).clamp(0.0, 1.0))
                .collect(),
        };
        head_mask.clamp_01();
        pl.lap("post");
        pl.print("bisenet");

        Ok(BisenetRegions {
            swap_mask: clean_swap,
            hair_ear_mask: eroded_hair,
            head_mask,
            cloth_hat_mask,
            cloth_only_mask,
            raw_head_union_mask,
            hair_ratio,
            skin_mask: Some(clean_skin),
            brow_mask: Some(clean_brow),
            mouth_mask: Some(clean_mouth),
        })
    }

    /// Warp single-pass `FFHQ_512` BiSeNet `swap_mask` & `skin_mask` into `ArcFace` swapper/restorer
    /// space (`size x size`) via `M_arcface * inv(M_ffhq)` using **`BorderMode::Constant(0.0)`**,
    /// plus soft elliptical chin merge so lower-chin regions outside `FFHQ_512` never reflect or clip.
    #[allow(clippy::too_many_arguments)]
    pub fn warp_bisenet_to_arcface(
        &self,
        regions_512: &BisenetRegions,
        m_ffhq: &Affine2x3,
        m_arcface: &Affine2x3,
        arcface_size: usize,
        elliptical_base: &MaskF32,
        eyebrow_preserve: f32,
        mouth_preserve: f32,
    ) -> (MaskF32, Option<MaskF32>) {
        let mut src_swap = regions_512.swap_mask.clone();
        let eb = eyebrow_preserve.clamp(0.0, 1.0);
        if eb > 0.001 {
            if let Some(brow) = &regions_512.brow_mask {
                for (s, &b) in src_swap.data.iter_mut().zip(brow.data.iter()) {
                    *s *= (1.0 - b * eb).clamp(0.0, 1.0);
                }
            }
        }
        let mp = mouth_preserve.clamp(0.0, 1.0);
        if mp > 0.001 {
            if let Some(mouth) = &regions_512.mouth_mask {
                for (s, &m) in src_swap.data.iter_mut().zip(mouth.data.iter()) {
                    *s *= (1.0 - m * mp).clamp(0.0, 1.0);
                }
            }
        }

        let Some(m_ffhq_inv) = m_ffhq.invert() else {
            return (elliptical_base.clone(), None);
        };
        let m_ffhq_to_arc = m_arcface.compose(&m_ffhq_inv);

        let mut warped_swap = fast_warp_affine_mask(
            &src_swap,
            &m_ffhq_to_arc,
            arcface_size,
            arcface_size,
            BorderMode::Constant(0.0),
        );
        warped_swap.clamp_01();

        // Exact FFHQ_512 spatial coverage inside ArcFace space (1.0 inside FFHQ crop, 0.0 outside)
        let ones = MaskF32::filled(src_swap.width, src_swap.height, 1.0);
        let ffhq_cov = fast_warp_affine_mask(
            &ones,
            &m_ffhq_to_arc,
            arcface_size,
            arcface_size,
            BorderMode::Constant(0.0),
        );

        // Soft elliptical chin merge: where lower chin/jaw extends slightly below FFHQ_512 coverage,
        // smoothly fall back to elliptical_base rather than clipping or reflecting borders.
        let chin_y_start = arcface_size as f32 * 0.56;
        let chin_y_span = (arcface_size as f32 * 0.16).max(4.0);
        for y in 0..arcface_size {
            let chin_zone = ((y as f32 - chin_y_start) / chin_y_span).clamp(0.0, 1.0);
            if chin_zone <= 0.0 {
                continue;
            }
            for x in 0..arcface_size {
                let idx = y * arcface_size + x;
                let cov = ffhq_cov.data[idx].clamp(0.0, 1.0);
                if cov < 0.999 {
                    let oob = (1.0 - cov) * chin_zone;
                    let ell = elliptical_base.data[idx];
                    warped_swap.data[idx] =
                        (warped_swap.data[idx] * (1.0 - oob) + ell * oob).clamp(0.0, 1.0);
                }
            }
        }
        let k = ((arcface_size as f32 * 0.045).round() as usize).max(3) | 1;
        warped_swap = fast_gaussian_blur_mask(&warped_swap, k, 0.0);
        warped_swap.clamp_01();

        let warped_skin = regions_512.skin_mask.as_ref().map(|sk| {
            let mut ws = fast_warp_affine_mask(
                sk,
                &m_ffhq_to_arc,
                arcface_size,
                arcface_size,
                BorderMode::Constant(0.0),
            );
            ws.clamp_01();
            ws
        });

        (warped_swap, warped_skin)
    }

    /// Build final `[0, 1]` fusion mask and optional skin mask in `ArcFace` crop space (`size x size`),
    /// optionally reusing precomputed single-pass `FFHQ_512` `BisenetRegions` and fusing verified `hyperswap_mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_fused_mask_with_skin(
        &mut self,
        target_arcface_bgr: &ImageBgr,
        aligned_kps5: &[[f32; 2]; 5],
        mask_mode: MaskMode,
        feather: f32,
        occlusion_enabled: bool,
        eyebrow_preserve: f32,
        mouth_preserve: f32,
        xseg_session: Option<&LoadedSession>,
        bisenet_regions_512: Option<(&BisenetRegions, &Affine2x3, &Affine2x3)>,
        bisenet_session_fallback: Option<&LoadedSession>,
        hyperswap_mask: Option<&MaskF32>,
        track_id: Option<u64>,
        temporal_alpha: f32,
        live_fast: bool,
        refresh_xseg: bool,
    ) -> Result<(MaskF32, Option<MaskF32>, Option<MaskF32>)> {
        let size = target_arcface_bgr.width;
        let base = build_elliptical_mask(size, feather);
        let mut skin_mask: Option<MaskF32> = None;
        let mut xseg_active: Option<MaskF32> = None;
        let mut mask = base.clone();
        let mut pl = crate::profiling::StageLap::new();

        if mask_mode != MaskMode::Ellipse {
            let has_bisenet = (bisenet_regions_512.is_some() || bisenet_session_fallback.is_some())
                && matches!(
                    mask_mode,
                    MaskMode::Auto | MaskMode::Fused | MaskMode::Bisenet
                );
            let use_xseg = occlusion_enabled
                && xseg_session.is_some()
                && if live_fast && mask_mode == MaskMode::Auto {
                    !has_bisenet
                } else {
                    matches!(mask_mode, MaskMode::Auto | MaskMode::Fused | MaskMode::Xseg)
                };

            if use_xseg {
                if let Some(xsess) = xseg_session {
                    let xseg = if live_fast && !refresh_xseg {
                        if let (Some(tid), Some(cached)) =
                            (track_id, track_id.and_then(|id| self.prev_xseg_masks.get(&id)))
                        {
                            if cached.width == size && cached.height == size {
                                let _ = tid;
                                cached.clone()
                            } else {
                                let m = self.predict_xseg_mask(xsess, target_arcface_bgr)?;
                                self.prev_xseg_masks.insert(tid, m.clone());
                                m
                            }
                        } else {
                            let m = self.predict_xseg_mask(xsess, target_arcface_bgr)?;
                            if let Some(tid) = track_id {
                                self.prev_xseg_masks.insert(tid, m.clone());
                            }
                            m
                        }
                    } else {
                        let m = self.predict_xseg_mask(xsess, target_arcface_bgr)?;
                        if let Some(tid) = track_id {
                            self.prev_xseg_masks.insert(tid, m.clone());
                        }
                        m
                    };
                    for i in 0..mask.data.len() {
                        mask.data[i] *= xseg.data[i];
                    }
                    xseg_active = Some(xseg);
                }
            }
            pl.lap("xseg");

            if let Some((dir, tag)) = crate::profiling::diag_dir_and_tag() {
                let p = std::path::Path::new(dir);
                let _ = std::fs::create_dir_all(p);
                if let Some(ref xm) = xseg_active {
                    let gray: Vec<u8> = xm.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                    let _ = image::save_buffer(p.join(format!("{tag}_xseg_mask.png")), &gray, xm.width as u32, xm.height as u32, image::ColorType::L8);
                }
            }

            if has_bisenet {
                let (bise, raw_skin) = if let Some((reg, m_ffhq, m_arc)) = bisenet_regions_512 {
                    self.warp_bisenet_to_arcface(
                        reg,
                        m_ffhq,
                        m_arc,
                        size,
                        &base,
                        eyebrow_preserve,
                        mouth_preserve,
                    )
                } else if let Some(bsess) = bisenet_session_fallback {
                    let reg = self.predict_bisenet_regions(bsess, target_arcface_bgr)?;
                    let smoothed = self.smooth_bisenet_regions(&reg, track_id, temporal_alpha);
                    let mut sw = smoothed.swap_mask.clone();
                    let eb = eyebrow_preserve.clamp(0.0, 1.0);
                    if eb > 0.001 {
                        if let Some(brow) = &smoothed.brow_mask {
                            for (s, &b) in sw.data.iter_mut().zip(brow.data.iter()) {
                                *s *= (1.0 - b * eb).clamp(0.0, 1.0);
                            }
                        }
                    }
                    let mp = mouth_preserve.clamp(0.0, 1.0);
                    if mp > 0.001 {
                        if let Some(mouth) = &smoothed.mouth_mask {
                            for (s, &m) in sw.data.iter_mut().zip(mouth.data.iter()) {
                                *s *= (1.0 - m * mp).clamp(0.0, 1.0);
                            }
                        }
                    }
                    (sw, smoothed.skin_mask)
                } else {
                    (base.clone(), None)
                };

                if let Some((dir, tag)) = crate::profiling::diag_dir_and_tag() {
                    let p = std::path::Path::new(dir);
                    let _ = std::fs::create_dir_all(p);
                    let gray: Vec<u8> = bise.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                    let _ = image::save_buffer(p.join(format!("{tag}_bise_mask.png")), &gray, bise.width as u32, bise.height as u32, image::ColorType::L8);
                }

                // Continuous trust weight against BiSeNet hat/cloth collapse inside XSeg-exposed landmark core
                let mut bise_trust = 1.0f32;
                if let Some(xa) = &xseg_active {
                    let pad_k = (size / 24).max(4) as f32;
                    let min_x = aligned_kps5.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
                    let max_x = aligned_kps5
                        .iter()
                        .map(|p| p[0])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let min_y = aligned_kps5.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
                    let max_y = aligned_kps5
                        .iter()
                        .map(|p| p[1])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let kx1 = ((min_x - pad_k).floor().max(0.0) as usize).min(size);
                    let kx2 = ((max_x + pad_k).ceil() as usize).min(size);
                    let ky1 = ((min_y - pad_k).floor().max(0.0) as usize).min(size);
                    let ky2 = ((max_y + pad_k).ceil() as usize).min(size);
                    if kx2 > kx1 && ky2 > ky1 {
                        let mut sum_b = 0.0f32;
                        let mut cnt = 0usize;
                        for y in ky1..ky2 {
                            for x in kx1..kx2 {
                                let idx = y * size + x;
                                if xa.data[idx] > 0.55 {
                                    sum_b += bise.data[idx];
                                    cnt += 1;
                                }
                            }
                        }
                        if cnt >= 16 {
                            let core_mean = sum_b / cnt as f32;
                            bise_trust = ((core_mean - 0.25) / 0.30).clamp(0.0, 1.0);
                        }
                    }
                }

                if bise_trust >= 0.999 {
                    for i in 0..mask.data.len() {
                        mask.data[i] *= bise.data[i];
                    }
                    skin_mask = raw_skin.map(|mut sk| {
                        for i in 0..sk.data.len() {
                            sk.data[i] *= base.data[i];
                        }
                        sk
                    });
                } else if bise_trust <= 0.001 {
                    skin_mask = Some(mask.clone());
                } else {
                    for i in 0..mask.data.len() {
                        let eff_b = bise_trust * bise.data[i] + (1.0 - bise_trust);
                        mask.data[i] *= eff_b;
                    }
                    skin_mask = match raw_skin {
                        Some(sk) => Some(MaskF32 {
                            width: size,
                            height: size,
                            data: sk
                                .data
                                .iter()
                                .enumerate()
                                .map(|(i, &s)| {
                                    (bise_trust * (s * base.data[i])
                                        + (1.0 - bise_trust) * mask.data[i])
                                        .clamp(0.0, 1.0)
                                })
                                .collect(),
                        }),
                        None => Some(mask.clone()),
                    };
                }
            } else if eyebrow_preserve > 0.001 {
                let brow_m = build_eyebrow_preserve_mask(aligned_kps5, size);
                let eb = eyebrow_preserve.clamp(0.0, 1.0);
                for (m, &b) in mask.data.iter_mut().zip(brow_m.data.iter()) {
                    *m *= (1.0 - b * eb).clamp(0.0, 1.0);
                }
            }

            // Fuse verified hyperswap learned mask softly via inward erosion + wide Gaussian feathering
            // strictly inside hyperswap_mask so outer cheeks/chin/jaw never pull unswapped target beard
            // pixels from outside hyperswap_mask, with a 0.85 floor only in the tight central inner-feature core.
            pl.lap("bisenet-warp");
            if let Some(hs) = hyperswap_mask {
                let hs_resized = if hs.width == size && hs.height == size {
                    std::borrow::Cow::Borrowed(hs)
                } else {
                    std::borrow::Cow::Owned(resize_mask(hs, size, size))
                };
                if let Ok(dir) = std::env::var("OSWF_DIAG_DIR") {
                    let tag = std::env::var("OSWF_DIAG_TAG").unwrap_or_else(|_| "diag".into());
                    let p = std::path::Path::new(&dir);
                    let _ = std::fs::create_dir_all(p);
                    let gray: Vec<u8> = hs_resized.data.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                    let _ = image::save_buffer(p.join(format!("{tag}_hs_mask.png")), &gray, hs_resized.width as u32, hs_resized.height as u32, image::ColorType::L8);
                }
                let erode_k = ((size as f32 * 0.038).round() as usize).clamp(5, 11) | 1;
                let blur_k = ((size as f32 * 0.12).round() as usize).max(15) | 1;
                let hs_eroded = fast_morph_rect(&hs_resized, erode_k, erode_k, false);
                let hs_blurred = fast_gaussian_blur_mask(&hs_eroded, blur_k, 0.0);
                let core_weight_mask = fast_gaussian_blur_mask(&base, ((size / 8) | 1).max(5), 0.0);
                for i in 0..mask.data.len() {
                    let hs_val = hs_resized.data[i].clamp(0.0, 1.0);
                    let hs_soft = hs_blurred.data[i].clamp(0.0, 1.0).min(hs_val);
                    let cw_inner = ((core_weight_mask.data[i] - 0.78) / 0.14).clamp(0.0, 1.0);
                    let hs_eff = hs_soft.max(cw_inner * 0.85).clamp(0.0, 1.0);
                    mask.data[i] *= hs_eff;
                }
            }
        }

        pl.lap("hyperswap-mask");
        mask.zero_border(2);
        mask.clamp_01();

        if let Some(tid) = track_id {
            if temporal_alpha > 0.0 {
                mask = adaptive_mask_ema(&mut self.prev_masks, tid, &mask, temporal_alpha);
            }
        }

        if let Some(ref mut sk) = skin_mask {
            sk.zero_border(2);
            sk.clamp_01();
        }

        pl.lap("ema");
        pl.print("mask");
        Ok((mask, skin_mask, xseg_active))
    }
}
