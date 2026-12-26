// Structural + compression noise feature channels, ported from student.py/core.py.
use crate::num;
use crate::cv2canny::canny_u8;
use crate::template::{left_template};
use rustfft::{Fft, FftDirection};
use rustfft::num_complex::Complex32;
use std::sync::Arc;

fn load_pinv() -> Vec<f32> {
    let bytes = include_bytes!("../assets/design_pinv.bin");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn load_design() -> Vec<f32> {
    let bytes = include_bytes!("../assets/design.bin");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

const PATCH: usize = 32;
const STRIDE: usize = 4;

fn detrend_patches(patches: &mut Vec<Vec<f32>>) {
    let pinv = load_pinv(); // 3x1024 row-major
    let design = load_design(); // 1024x3 row-major
    let n = PATCH * PATCH;
    for p in patches.iter_mut() {
        // coef = pinv(3x1024) @ p  => 3 coeffs
        let mut coef = [0f32; 3];
        for r in 0..3 {
            let mut acc = 0f32;
            for i in 0..n {
                acc += pinv[r * n + i] * p[i];
            }
            coef[r] = acc;
        }
        // p -= design @ coef
        for i in 0..n {
            let mut acc = 0f32;
            for r in 0..3 {
                acc += design[i * 3 + r] * coef[r];
            }
            p[i] -= acc;
        }
        let mean = p.iter().sum::<f32>() / n as f32;
        for v in p.iter_mut() { *v -= mean; }
    }
}

// extract stride-4 patch grid from padded image; returns flattened patches (ny*nx, 1024)
fn extract_patches(padded: &[f32], ph: usize, pw: usize) -> (Vec<Vec<f32>>, usize, usize) {
    let pad = PATCH / 2;
    let stride_padded_w = pw + 2 * pad;
    let nyslots = ph + 1; // sliding window positions before stride subsampling
    let nxslots = pw + 1;
    let ny = (nyslots + STRIDE - 1) / STRIDE;
    let nx = (nxslots + STRIDE - 1) / STRIDE;
    let mut patches = Vec::with_capacity(ny * nx);
    for iy in 0..ny {
        for ix in 0..nx {
            let y0 = iy * STRIDE;
            let x0 = ix * STRIDE;
            let mut p = vec![0f32; PATCH * PATCH];
            for y in 0..PATCH {
                for x in 0..PATCH {
                    p[y * PATCH + x] = padded[(y0 + y) * stride_padded_w + (x0 + x)];
                }
            }
            patches.push(p);
        }
    }
    (patches, ny, nx)
}

fn pad_edge(img: &[f32], h: usize, w: usize, pad: usize) -> Vec<f32> {
    let pw = w + 2 * pad;
    let ph = h + 2 * pad;
    let mut out = vec![0f32; ph * pw];
    for y in 0..ph {
        for x in 0..pw {
            let sy = num::clampi(y as i64 - pad as i64, 0, h as i64 - 1) as usize;
            let sx = num::clampi(x as i64 - pad as i64, 0, w as i64 - 1) as usize;
            out[y * pw + x] = img[sy * w + sx];
        }
    }
    out
}

fn hanning32() -> Vec<f32> {
    (0..PATCH).map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / 31.0).cos()).collect()
}

fn band_mask() -> Vec<bool> {
    let c = (PATCH - 1) as f32 / 2.0;
    let mut m = vec![false; PATCH * PATCH];
    for y in 0..PATCH {
        for x in 0..PATCH {
            let r = ((y as f32 - c).powi(2) + (x as f32 - c).powi(2)).sqrt();
            m[y * PATCH + x] = r >= 5.0 && r <= 14.0;
        }
    }
    m
}

fn fft2_32(p: &[f32], fft: &Arc<dyn Fft<f32>>) -> Vec<Complex32> {
    // rows then cols, then fftshift (rotate by 16 on both axes)
    let mut data: Vec<Complex32> = p.iter().map(|v| Complex32::new(*v, 0.0)).collect();
    let mut buf = vec![Complex32::new(0.0, 0.0); PATCH];
    // rows
    for y in 0..PATCH {
        let mut row: Vec<Complex32> = data[y * PATCH..(y + 1) * PATCH].to_vec();
        fft.process_with_scratch(&mut row, &mut buf);
        for x in 0..PATCH { data[y * PATCH + x] = row[x]; }
    }
    // cols
    for x in 0..PATCH {
        let mut col: Vec<Complex32> = (0..PATCH).map(|y| data[y * PATCH + x]).collect();
        fft.process_with_scratch(&mut col, &mut buf);
        for y in 0..PATCH { data[y * PATCH + x] = col[y]; }
    }
    // fftshift even dim: rotate half
    let half = PATCH / 2;
    let mut out = vec![Complex32::new(0.0, 0.0); PATCH * PATCH];
    for y in 0..PATCH {
        for x in 0..PATCH {
            let sy = (y + half) % PATCH;
            let sx = (x + half) % PATCH;
            out[y * PATCH + x] = data[sy * PATCH + sx];
        }
    }
    out
}

pub fn spectral_maps(gray: &[f32], ph: usize, pw: usize) -> (Vec<f32>, Vec<f32>) {
    let padded = pad_edge(gray, ph, pw, PATCH / 2);
    let (mut patches, ny, nx) = extract_patches(&padded, ph, pw);
    detrend_patches(&mut patches);
    let fft = rustfft::FftPlanner::new().plan_fft(PATCH, FftDirection::Forward);
    let w1 = hanning32();
    let band = band_mask();
    let npatches = patches.len();
    let mut peaks_all = vec![0f32; npatches];
    let mut energy_all = vec![0f32; npatches];
    for (pi, p) in patches.iter().enumerate() {
        // apply 2d window
        let mut pw2 = vec![0f32; PATCH * PATCH];
        for y in 0..PATCH {
            for x in 0..PATCH {
                pw2[y * PATCH + x] = p[y * PATCH + x] * w1[y] * w1[x];
            }
        }
        let spec = fft2_32(&pw2, &fft);
        let mut vmax = 0f32;
        let mut vsum = 0f32;
        let mut vcount = 0f32;
        for i in 0..PATCH * PATCH {
            if band[i] {
                let power = spec[i].norm_sqr();
                if power > vmax { vmax = power; }
                vsum += power;
                vcount += 1.0;
            }
        }
        let mean = vsum / vcount;
        peaks_all[pi] = vmax / mean.max(1e-9);
        energy_all[pi] = (vsum / (PATCH * PATCH) as f32 / (PATCH * PATCH) as f32).sqrt();
    }
    // crop to len(ys) x len(xs) where ys=range(0,ph,4)
    let lys = (ph + STRIDE - 1) / STRIDE + if ph % STRIDE == 0 { 1 } else { 0 };
    // python: ys = list(range(0, ph, stride)) => len = ceil(ph/stride)
    let lys = (ph + STRIDE - 1) / STRIDE;
    let lxs = (pw + STRIDE - 1) / STRIDE;
    let _ = lys;
    let mut peaks_small = vec![0f32; lys * lxs];
    let mut energy_small = vec![0f32; lys * lxs];
    for y in 0..lys {
        for x in 0..lxs {
            peaks_small[y * lxs + x] = peaks_all[y * nx + x];
            energy_small[y * lxs + x] = energy_all[y * nx + x];
        }
    }
    (resize_linear_pub(&peaks_small, lys, lxs, ph, pw), resize_linear_pub(&energy_small, lys, lxs, ph, pw))
}

pub fn resize_linear_pub(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<f32> {
    crate::detect::resize_linear(src, sh, sw, dh, dw)
}

pub fn oscillation_maps(gray: &[f32], ph: usize, pw: usize) -> Vec<f32> {
    let padded = pad_edge(gray, ph, pw, PATCH / 2);
    let (mut patches, ny, nx) = extract_patches(&padded, ph, pw);
    detrend_patches(&mut patches);
    let n = PATCH * PATCH;
    let npatches = patches.len();
    let mut best = vec![0f32; npatches];
    for (pi, p) in patches.iter().enumerate() {
        let variance = p.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-9;
        let mut pbest = 0f32;
        for (dy, dx) in [(0i64, 1i64), (1, 0), (1, 1), (1, -1)] {
            let mut corr = [0f32; 6];
            for k in 1..7usize {
                let oy = dy * k as i64;
                let ox = dx * k as i64;
                let mut acc = 0f32;
                let mut cnt = 0usize;
                for y in 0..PATCH as i64 {
                    for x in 0..PATCH as i64 {
                        let ay = y + oy;
                        let ax = x + ox;
                        if ay >= 0 && ay < PATCH as i64 && ax >= 0 && ax < PATCH as i64 {
                            // python: aa = patches[oy:, ox:], bb = patches[:patch-oy, :patch-ox] => pairs (y+oy,x+ox) with (y,x)
                            acc += p[(ay as usize) * PATCH + ax as usize] * p[y as usize * PATCH + x as usize];
                            cnt += 1;
                        }
                    }
                }
                corr[k - 1] = acc / cnt as f32 / variance;
            }
            for k in 1..4usize {
                let negative = (-corr[k - 1]).max(0.0);
                let hi = (2 * k + 3).min(6);
                let mut positive = 0f32;
                for j in k..hi {
                    if corr[j] > positive { positive = corr[j]; }
                }
                let score = (negative * positive.max(0.0)).sqrt();
                if score > pbest { pbest = score; }
            }
        }
        if variance < 4.0 { pbest = 0.0; }
        best[pi] = pbest;
    }
    let lys = (ph + STRIDE - 1) / STRIDE;
    let lxs = (pw + STRIDE - 1) / STRIDE;
    let mut small = vec![0f32; lys * lxs];
    for y in 0..lys {
        for x in 0..lxs {
            small[y * lxs + x] = best[y * nx + x];
        }
    }
    resize_linear_pub(&small, lys, lxs, ph, pw)
}

pub fn vesselness(gray: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for sigma in [1.0f32, 1.5, 2.0, 3.0] {
        let hxx = num::gaussian_filter_deriv(gray, h, w, sigma, 0, 2);
        let hxy = num::gaussian_filter_deriv(gray, h, w, sigma, 1, 1);
        let hyy = num::gaussian_filter_deriv(gray, h, w, sigma, 2, 0);
        let s2 = sigma * sigma;
        for i in 0..h * w {
            let xx = hxx[i] * s2;
            let xy = hxy[i] * s2;
            let yy = hyy[i] * s2;
            let trace = xx + yy;
            let diff = ((xx - yy) * (xx - yy) + 4.0 * xy * xy).sqrt();
            let l1 = (trace - diff) / 2.0;
            let l2 = (trace + diff) / 2.0;
            let smaller = l1.abs().min(l2.abs());
            let larger = l1.abs().max(l2.abs());
            let ratio = smaller / larger.max(1e-6);
            let magnitude = (smaller * smaller + larger * larger).sqrt();
            let beta = 0.7f32;
            let c = 12.0f32;
            let response = (-(ratio * ratio) / (2.0 * beta * beta)).exp() * (1.0 - (-(magnitude * magnitude) / (2.0 * c * c)).exp());
            if response > out[i] { out[i] = response; }
        }
    }
    out
}

pub fn coherent_ridge_detail(gray: &[f32], h: usize, w: usize) -> Vec<bool> {
    let resp = vesselness(gray, h, w);
    let ridges: Vec<bool> = resp.iter().map(|v| *v > 0.2).collect();
    let closed = num::binary_close(&ridges, h, w, 3);
    let (labels, count) = num::connected_components(&closed, h, w);
    let mut valid = vec![false; h * w];
    // per-component bounding box test
    for label in 1..=count as i32 {
        let mut minx = w;
        let mut maxx = 0usize;
        let mut miny = h;
        let mut maxy = 0usize;
        let mut size = 0usize;
        for y in 0..h {
            for x in 0..w {
                if labels[y * w + x] == label {
                    size += 1;
                    if x < minx { minx = x; }
                    if x > maxx { maxx = x; }
                    if y < miny { miny = y; }
                    if y > maxy { maxy = y; }
                }
            }
        }
        if size < 8 { continue; }
        let length = (maxx - minx + 1).max(maxy - miny + 1);
        if length >= 18 {
            for i in 0..h * w {
                if labels[i] == label { valid[i] = true; }
            }
        }
    }
    num::binary_dilate(&valid, h, w, 3, 1)
}

pub fn large_scale_structure(roi_rgb: &[u8], h: usize, w: usize) -> Vec<bool> {
    // blur each channel in uint8, canny per channel, closing, component filter, dilate 2
    let mut edges = vec![false; h * w];
    for c in 0..3 {
        let plane: Vec<u8> = (0..h * w).map(|i| roi_rgb[i * 3 + c]).collect();
        let blurred = num::cv2_gaussian_blur_u8(&plane, h, w, 4.0);
        let bu8: Vec<u8> = blurred.iter().map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8).collect();
        let e = canny_u8(&bu8, h, w, 5.0, 15.0);
        for i in 0..h * w {
            if e[i] { edges[i] = true; }
        }
    }
    let closed = num::binary_close(&edges, h, w, 3);
    let (labels, count) = num::connected_components(&closed, h, w);
    let mut valid = vec![false; h * w];
    for label in 1..=count as i32 {
        let mut minx = w;
        let mut maxx = 0usize;
        let mut miny = h;
        let mut maxy = 0usize;
        let mut size = 0usize;
        for y in 0..h {
            for x in 0..w {
                if labels[y * w + x] == label {
                    size += 1;
                    if x < minx { minx = x; }
                    if x > maxx { maxx = x; }
                    if y < miny { miny = y; }
                    if y > maxy { maxy = y; }
                }
            }
        }
        if size < 5 { continue; }
        let length = (maxx - minx + 1).max(maxy - miny + 1);
        if length >= 12 {
            for i in 0..h * w {
                if labels[i] == label { valid[i] = true; }
            }
        }
    }
    num::binary_dilate(&valid, h, w, 3, 2)
}

pub struct StructFeatures {
    pub features: Vec<f32>, // 5 x th x tw (zero outside roi)
    pub detail_mask: Vec<f32>, // th x tw
}

// inverse_tile: rgb f32 th x tw x3 interleaved; roi is bottom-left 70x230
pub fn structure_features_tile(tile: &[f32], th: usize, tw: usize) -> StructFeatures {
    let mut features = vec![0f32; 5 * th * tw];
    let mut detail_out = vec![0f32; th * tw];
    let rh = 70.min(th);
    let rw = 230.min(tw);
    let y0 = th - rh;
    // roi rgb -> gray + uint8
    let mut gray = vec![0f32; rh * rw];
    let mut u8roi = vec![0u8; rh * rw * 3];
    for y in 0..rh {
        for x in 0..rw {
            let i = ((y0 + y) * tw + x) * 3;
            gray[y * rw + x] = (tile[i] + tile[i + 1] + tile[i + 2]) / 3.0;
            for c in 0..3 {
                u8roi[(y * rw + x) * 3 + c] = tile[i + c].round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let (peaks, mut energy) = spectral_maps(&gray, rh, rw);
    let osc = oscillation_maps(&gray, rh, rw);
    let t = left_template();
    let amax = t.alpha.iter().cloned().fold(0f32, f32::max).max(1e-6);
    let mut spectral_detail = vec![false; rh * rw];
    for y in 0..rh {
        for x in 0..rw {
            let i = y * rw + x;
            let ai = if y >= rh - t.h && x < t.w { t.alpha[(y - (rh - t.h)) * t.w + x] / amax } else { 0.0 };
            let cut = 7.0 + 3.0 * ai;
            spectral_detail[i] = peaks[i] > 12.0 && energy[i] > cut;
            if osc[i] > 0.25 {
                spectral_detail[i] = true;
                if energy[i] < 20.0 { energy[i] = 20.0; }
            }
        }
    }
    let ridge = coherent_ridge_detail(&gray, rh, rw);
    let large = large_scale_structure(&u8roi, rh, rw);
    let mut final_weight = vec![0f32; rh * rw];
    let mut exact = vec![0f32; rh * rw];
    for i in 0..rh * rw {
        let detail = spectral_detail[i] || ridge[i] || large[i];
        final_weight[i] = if detail { 0.0 } else { 1.0 };
        exact[i] = if spectral_detail[i] { 1.0 } else { 0.0 };
    }
    let fw = num::gaussian_filter(&final_weight, rh, rw, 0.25);
    let dm = num::gaussian_filter(&exact, rh, rw, 0.5);
    // write roi features into full tile channels
    for y in 0..rh {
        for x in 0..rw {
            let fi = (y0 + y) * tw + x;
            let ri = y * rw + x;
            features[0 * th * tw + fi] = (peaks[ri] / 30.0).clamp(0.0, 1.0);
            features[1 * th * tw + fi] = (energy[ri] / 30.0).clamp(0.0, 1.0);
            features[2 * th * tw + fi] = if ridge[ri] { 1.0 } else { 0.0 };
            features[3 * th * tw + fi] = if large[ri] { 1.0 } else { 0.0 };
            features[4 * th * tw + fi] = fw[ri].clamp(0.0, 1.0);
            detail_out[fi] = dm[ri].clamp(0.0, 1.0);
        }
    }
    StructFeatures { features, detail_mask: detail_out }
}

// compression noise features: 6 channels th x tw
pub fn compression_noise_features_tile(tile: &[f32], th: usize, tw: usize) -> Vec<f32> {
    let mut out = vec![0f32; 6 * th * tw];
    let rh = 70.min(th);
    let rw = 230.min(tw);
    let y0 = th - rh;
    let mut lum = vec![0f32; rh * rw];
    let mut chroma = vec![vec![0f32; rh * rw]; 3];
    for y in 0..rh {
        for x in 0..rw {
            let i = ((y0 + y) * tw + x) * 3;
            let l = (tile[i] + tile[i + 1] + tile[i + 2]) / 3.0;
            lum[y * rw + x] = l;
            for c in 0..3 {
                chroma[c][y * rw + x] = tile[i + c] - l;
            }
        }
    }
    let lum_blur = num::gaussian_filter(&lum, rh, rw, 0.8);
    let hp_l: Vec<f32> = lum.iter().zip(lum_blur.iter()).map(|(a, b)| (a - b).abs()).collect();
    let noise_l = num::gaussian_filter(&hp_l, rh, rw, 1.0);
    let mut hp_c_mean = vec![0f32; rh * rw];
    for c in 0..3 {
        let blur = num::gaussian_filter(&chroma[c], rh, rw, 0.8);
        for i in 0..rh * rw {
            hp_c_mean[i] += (chroma[c][i] - blur[i]).abs() / 3.0;
        }
    }
    let noise_c = num::gaussian_filter(&hp_c_mean, rh, rw, 1.0);
    // margin noise percentile 60
    let mut margin_vals = Vec::new();
    for y in 0..rh {
        for x in 0..rw {
            if y < 18 || x >= 205 {
                margin_vals.push(noise_l[y * rw + x]);
            }
        }
    }
    let margin_noise = num::percentile(&mut margin_vals, 60.0);
    // gradient flat mask
    let gx = num::scipy_sobel(&lum, rh, rw, 1);
    let gy = num::scipy_sobel(&lum, rh, rw, 0);
    let grad: Vec<f32> = gx.iter().zip(gy.iter()).map(|(a, b)| (a * a + b * b).sqrt()).collect();
    let mut gvals = grad.clone();
    let g55 = num::percentile(&mut gvals, 55.0);
    let mut flat_hp = Vec::new();
    for i in 0..rh * rw {
        if grad[i] <= g55 { flat_hp.push(hp_l[i]); }
    }
    let flat_p90 = num::percentile(&mut flat_hp, 90.0);
    // alpha core inner noise
    let t = left_template();
    let mut inner_vals = Vec::new();
    for y in 0..rh {
        for x in 0..rw {
            if y >= rh - t.h && x < t.w && t.alpha[(y - (rh - t.h)) * t.w + x] > 0.02 {
                inner_vals.push(noise_l[y * rw + x]);
            }
        }
    }
    let inner_noise = num::percentile(&mut inner_vals, 60.0);
    let residue_ratio = inner_noise / (margin_noise + 0.5);
    let ch3val = (flat_p90 / 3.0).clamp(0.0, 1.0).sqrt();
    let ch4val = (margin_noise / 4.0).clamp(0.0, 1.0).sqrt();
    let ch6val = (residue_ratio / 3.0).clamp(0.0, 1.0).sqrt();
    for y in 0..rh {
        for x in 0..rw {
            let fi = (y0 + y) * tw + x;
            let ri = y * rw + x;
            out[0 * th * tw + fi] = (noise_l[ri] / 4.0).clamp(0.0, 1.0).sqrt();
            out[1 * th * tw + fi] = (noise_c[ri] / 2.0).clamp(0.0, 1.0).sqrt();
            out[2 * th * tw + fi] = ch3val;
            out[3 * th * tw + fi] = ch4val;
            out[4 * th * tw + fi] = (noise_l[ri] / (margin_noise + 0.5) / 3.0).clamp(0.0, 1.0).sqrt();
            out[5 * th * tw + fi] = ch6val;
        }
    }
    out
}

// inverse watermark noise ratio (for the correction gates); variant left uses 230-wide roi, right uses 246 + right template
pub fn inverse_watermark_noise_ratio(tile: &[f32], th: usize, tw: usize, variant_right: bool, right_alpha: &[f32], right_h: usize, right_w: usize) -> f32 {
    let rw = if variant_right { 246.min(tw) } else { 230.min(tw) };
    let rh = 70.min(th);
    let y0 = th - rh;
    let mut lum = vec![0f32; rh * rw];
    for y in 0..rh {
        for x in 0..rw {
            let i = ((y0 + y) * tw + x) * 3;
            lum[y * rw + x] = (tile[i] + tile[i + 1] + tile[i + 2]) / 3.0;
        }
    }
    let blur = num::gaussian_filter(&lum, rh, rw, 0.8);
    let hp: Vec<f32> = lum.iter().zip(blur.iter()).map(|(a, b)| (a - b).abs()).collect();
    let noise = num::gaussian_filter(&hp, rh, rw, 1.0);
    let lt = left_template();
    let (ta, tth, ttw): (&[f32], usize, usize) = if variant_right {
        (right_alpha, right_h, right_w)
    } else {
        (lt.alpha.as_slice(), lt.h, lt.w)
    };
    let mut margin_vals = Vec::new();
    let mut inner_vals = Vec::new();
    for y in 0..rh {
        for x in 0..rw {
            let i = y * rw + x;
            let in_margin = y < 18 || (!variant_right && x >= 205);
            if in_margin { margin_vals.push(noise[i]); }
            let in_alpha = y >= rh - tth && x < ttw && ta[(y - (rh - tth)) * ttw + x] > 0.02;
            if in_alpha { inner_vals.push(noise[i]); }
        }
    }
    if margin_vals.is_empty() || inner_vals.is_empty() { return 1.0; }
    let mn = num::percentile(&mut margin_vals, 60.0);
    let inn = num::percentile(&mut inner_vals, 60.0);
    inn / (mn + 0.5)
}
