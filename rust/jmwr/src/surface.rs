// smooth_surface_correction port: polynomial surface fit + edge-aware diffusion + gating.
use crate::num;
use crate::features;
use crate::detect::resize_linear;

// solve small dense least squares: min ||Ax - b|| via normal equations, f64
fn lstsq(a: &[Vec<f64>], b: &[f64], ncoef: usize) -> Vec<f64> {
    let n = a.len();
    let mut ata = vec![vec![0f64; ncoef]; ncoef];
    let mut atb = vec![0f64; ncoef];
    for i in 0..n {
        for r in 0..ncoef {
            atb[r] += a[i][r] * b[i];
            for c in 0..ncoef {
                ata[r][c] += a[i][r] * a[i][c];
            }
        }
    }
    // gaussian elimination with partial pivot
    let mut m = ata;
    let mut x = atb;
    for col in 0..ncoef {
        let mut piv = col;
        for r in col + 1..ncoef {
            if m[r][col].abs() > m[piv][col].abs() { piv = r; }
        }
        m.swap(col, piv);
        x.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-12 { continue; }
        for r in 0..ncoef {
            if r == col { continue; }
            let f = m[r][col] / d;
            if f != 0.0 {
                for c in col..ncoef {
                    m[r][c] -= f * m[col][c];
                }
                x[r] -= f * x[col];
            }
        }
    }
    let mut out = vec![0f64; ncoef];
    for i in 0..ncoef {
        out[i] = if m[i][i].abs() > 1e-12 { x[i] / m[i][i] } else { 0.0 };
    }
    out
}

// returns (fitted interleaved rgb f32, residual max-over-channels)
pub fn fit_polynomial_surface(img: &[f32], h: usize, w: usize, alpha: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = h * w;
    // design terms
    let mut xn = vec![0f64; n];
    let mut yn = vec![0f64; n];
    for y in 0..h {
        for x in 0..w {
            xn[y * w + x] = x as f64 / w.max(1) as f64 * 2.0 - 1.0;
            yn[y * w + x] = y as f64 / h.max(1) as f64 * 2.0 - 1.0;
        }
    }
    let mut design = vec![vec![0f64; 6]; n];
    for i in 0..n {
        design[i][0] = 1.0;
        design[i][1] = xn[i];
        design[i][2] = yn[i];
        design[i][3] = xn[i] * xn[i];
        design[i][4] = xn[i] * yn[i];
        design[i][5] = yn[i] * yn[i];
    }
    let mut base_weight = vec![0f32; n];
    let mut outside = vec![false; n];
    for i in 0..n {
        outside[i] = alpha[i] < 0.01;
        let bw = (1.0 - alpha[i].clamp(0.0, 1.0)).powi(5);
        base_weight[i] = bw.max(if outside[i] { 0.95 } else { 0.0 });
    }
    let mut fitted = vec![0f32; n * 3];
    let mut residual = vec![0f32; n];
    for channel in 0..3 {
        let values: Vec<f64> = (0..n).map(|i| img[i * 3 + channel] as f64).collect();
        let mut weights: Vec<f64> = base_weight.iter().map(|v| (*v as f64).sqrt() + 1e-6).collect();
        let mut fit = vec![0f64; n];
        let mut coef = vec![0f64; 6];
        for _iter in 0..3 {
            // weighted rows
            let wa: Vec<Vec<f64>> = design.iter().enumerate().map(|(i, row)| {
                row.iter().map(|v| v * weights[i]).collect()
            }).collect();
            let wv: Vec<f64> = values.iter().enumerate().map(|(i, v)| v * weights[i]).collect();
            coef = lstsq(&wa, &wv, 6);
            for i in 0..n {
                fit[i] = design[i].iter().zip(coef.iter()).map(|(a, b)| a * b).sum();
            }
            // robust reweight
            let mut err = vec![0f64; n];
            let mut outside_errs = Vec::new();
            for i in 0..n {
                err[i] = (values[i] - fit[i]).abs();
                if outside[i] { outside_errs.push(err[i] as f32); }
            }
            let scale = if !outside_errs.is_empty() {
                (num::percentile(&mut outside_errs, 70.0) as f64 * 1.8).max(1.0)
            } else { 1.0 };
            for i in 0..n {
                let robust = 1.0 / (1.0 + (err[i] / scale) * (err[i] / scale));
                weights[i] = ((base_weight[i] as f64) * robust).sqrt() + 1e-6;
            }
        }
        for i in 0..n {
            fitted[i * 3 + channel] = fit[i] as f32;
            let e = (values[i] - fit[i]).abs() as f32;
            if e > residual[i] { residual[i] = e; }
        }
    }
    (fitted, residual)
}

pub fn masked_mean(values: &[f32], valid: &[f32], h: usize, w: usize, k: usize) -> Vec<f32> {
    let prod: Vec<f32> = values.iter().zip(valid.iter()).map(|(a, b)| a * b).collect();
    let nume = num::box_filter(&prod, h, w, k);
    let deno = num::box_filter(valid, h, w, k);
    nume.iter().zip(deno.iter()).map(|(a, b)| a / b.max(1e-3)).collect()
}

// bicgstab solve for nonsymmetric sparse system given as dense row-callback
struct SparseSys {
    n: usize,
    // row i: list of (col, val)
    rows: Vec<Vec<(usize, f64)>>,
}

impl SparseSys {
    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0f64; self.n];
        for i in 0..self.n {
            let mut acc = 0f64;
            for &(c, v) in &self.rows[i] {
                acc += v * x[c];
            }
            out[i] = acc;
        }
        out
    }
}

fn bicgstab(sys: &SparseSys, b: &[f64], tol: f64, maxiter: usize) -> Vec<f64> {
    let n = sys.n;
    let mut x = vec![0f64; n];
    let mut r: Vec<f64> = b.to_vec();
    let r0 = r.clone();
    let mut rho = 1f64;
    let mut alpha = 1f64;
    let mut omega = 1f64;
    let mut v = vec![0f64; n];
    let mut p = vec![0f64; n];
    let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    for _ in 0..maxiter {
        let rho_new: f64 = r0.iter().zip(r.iter()).map(|(a, b)| a * b).sum();
        if rho_new.abs() < 1e-30 { break; }
        let beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        v = sys.matvec(&p);
        let denom: f64 = r0.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        if denom.abs() < 1e-30 { break; }
        alpha = rho / denom;
        let mut s = vec![0f64; n];
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let snorm = s.iter().map(|v| v * v).sum::<f64>().sqrt();
        if snorm < tol * bnorm {
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            break;
        }
        let t = sys.matvec(&s);
        let tt: f64 = t.iter().map(|v| v * v).sum();
        if tt < 1e-30 { break; }
        let ts: f64 = t.iter().zip(s.iter()).map(|(a, b)| a * b).sum();
        omega = ts / tt;
        for i in 0..n {
            x[i] += alpha * p[i] + omega * s[i];
        }
        for i in 0..n {
            r[i] = s[i] - omega * t[i];
        }
        let rnorm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rnorm < tol * bnorm { break; }
        if omega.abs() < 1e-30 { break; }
    }
    x
}

// diffuse fill: img rgb f32 interleaved h x w, mask bool h x w
pub fn diffuse_fill(img: &[f32], h: usize, w: usize, mask: &[bool], data_weight: &[f32], edge_k: f32) -> Vec<f32> {
    let sh = (h / 2).max(2);
    let sw = (w / 2).max(2);
    // area downscale per channel
    let mut small = vec![0f32; sh * sw * 3];
    for c in 0..3 {
        let plane: Vec<f32> = (0..h * w).map(|i| img[i * 3 + c]).collect();
        let down = num::resize_area(&plane, h, w, sh, sw);
        for i in 0..sh * sw {
            small[i * 3 + c] = down[i];
        }
    }
    let maskf: Vec<f32> = mask.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect();
    let small_maskf = num::resize_area(&maskf, h, w, sh, sw);
    let small_mask: Vec<bool> = small_maskf.iter().map(|v| *v > 0.25).collect();
    if !small_mask.iter().any(|v| *v) || small_mask.iter().all(|v| *v) {
        return img.to_vec();
    }
    // guide = blur of mean channels, sigma 0.5
    let meanplane: Vec<f32> = (0..sh * sw).map(|i| (small[i * 3] + small[i * 3 + 1] + small[i * 3 + 2]) / 3.0).collect();
    let guide = num::cv2_gaussian_blur(&meanplane, sh, sw, 0.5);
    let gx = num::cv2_sobel(&guide, sh, sw, 1, 0);
    let gy = num::cv2_sobel(&guide, sh, sw, 0, 1);
    let mut conductance = vec![0f32; sh * sw];
    for i in 0..sh * sw {
        let gxx = gx[i] * 0.125;
        let gyy = gy[i] * 0.125;
        let grad = (gxx * gxx + gyy * gyy).sqrt();
        conductance[i] = (-((grad / edge_k.max(1e-3)).powi(2))).exp() + 1e-3;
    }
    // neighbor with edge replication
    let neighbor = |arr: &[f32], dy: i64, dx: i64, out: &mut Vec<f32>| {
        for y in 0..sh {
            for x in 0..sw {
                let yy = num::clampi(y as i64 + dy, 0, sh as i64 - 1) as usize;
                let xx = num::clampi(x as i64 + dx, 0, sw as i64 - 1) as usize;
                out[y * sw + x] = arr[yy * sw + xx];
            }
        }
    };
    let directions = [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)];
    let mut weights: Vec<Vec<f32>> = Vec::new();
    let mut weight_sum = vec![0f32; sh * sw];
    for &(dy, dx) in &directions {
        let mut near = vec![0f32; sh * sw];
        neighbor(&conductance, dy, dx, &mut near);
        let mut wt = vec![0f32; sh * sw];
        for i in 0..sh * sw {
            wt[i] = (conductance[i] + near[i]) * 0.5;
            weight_sum[i] += wt[i];
        }
        weights.push(wt);
    }
    // small data weight
    let small_dw = num::resize_area(data_weight, h, w, sh, sw);
    let small_dw: Vec<f32> = small_dw.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    // median anchor
    let mut original = small.clone();
    for c in 0..3 {
        let plane: Vec<f32> = (0..sh * sw).map(|i| small[i * 3 + c]).collect();
        let med = num::cv2_median_blur3(&plane, sh, sw);
        for i in 0..sh * sw {
            original[i * 3 + c] = med[i];
        }
    }
    // build sparse system over masked pixels
    let npix = sh * sw;
    let mut pos = vec![-1i64; npix];
    let mut midx = Vec::new();
    for i in 0..npix {
        if small_mask[i] {
            pos[i] = midx.len() as i64;
            midx.push(i);
        }
    }
    let n_masked = midx.len();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_masked];
    let mut bconst = vec![vec![0f64; 3]; n_masked];
    for mi in 0..n_masked {
        rows[mi].push((mi, 1.0));
    }
    for (di, &(dy, dx)) in directions.iter().enumerate() {
        let weight = &weights[di];
        for (mi, &pix) in midx.iter().enumerate() {
            let y = pix / sw;
            let x = pix % sw;
            let ny = num::clampi(y as i64 + dy, 0, sh as i64 - 1) as usize;
            let nx = num::clampi(x as i64 + dx, 0, sw as i64 - 1) as usize;
            let q = ny * sw + nx;
            let wf = weight[pix] / weight_sum[pix].max(1e-8);
            let dm = small_dw[pix] as f64;
            let coeffm = wf as f64 * (1.0 - dm);
            let is_self = q == pix;
            let qpos = pos[q];
            if qpos >= 0 && !is_self {
                rows[mi].push((qpos as usize, -coeffm));
            } else if is_self {
                rows[mi].push((mi, -coeffm));
            } else if qpos < 0 && !is_self {
                for c in 0..3 {
                    bconst[mi][c] += coeffm * small[q * 3 + c] as f64;
                }
            }
        }
    }
    for (mi, &pix) in midx.iter().enumerate() {
        let dm = small_dw[pix] as f64;
        for c in 0..3 {
            bconst[mi][c] += dm * original[pix * 3 + c] as f64;
        }
    }
    // merge duplicate entries per row and solve per channel
    let sys = SparseSys { n: n_masked, rows: rows.iter().map(|row| {
        let mut merged: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
        for &(c, v) in row {
            *merged.entry(c).or_insert(0.0) += v;
        }
        merged.into_iter().collect()
    }).collect() };
    let mut values = small.clone();
    for c in 0..3 {
        let b: Vec<f64> = bconst.iter().map(|row| row[c]).collect();
        let solved = bicgstab(&sys, &b, 1e-9, 2000);
        for (mi, _) in midx.iter().enumerate() {
            values[midx[mi] * 3 + c] = solved[mi] as f32;
        }
    }
    // upsample back with cubic
    let mut out = vec![0f32; h * w * 3];
    for c in 0..3 {
        let plane: Vec<f32> = (0..sh * sw).map(|i| values[i * 3 + c]).collect();
        let up = num::resize_cubic_up(&plane, sh, sw, h, w);
        for i in 0..h * w {
            out[i * 3 + c] = up[i];
        }
    }
    out
}

pub struct SurfaceCfg {
    pub variant_right: bool,
}

fn surface_alpha(ph: usize, pw: usize, variant_right: bool) -> Vec<f32> {
    let t = if variant_right { crate::template::right_template() } else { crate::template::left_template() };
    let ah = t.h.min(ph);
    let aw = t.w.min(pw);
    let mut alpha = vec![0f32; ph * pw];
    for y in 0..ah {
        for x in 0..aw {
            alpha[(ph - ah + y) * pw + x] = t.alpha[(t.h - ah + y) * t.w + x];
        }
    }
    alpha
}

// inverse/restored: rgb f32 interleaved, full crop size h x w. Returns corrected copy of restored.
pub fn smooth_surface_correction(
    inverse: &[f32], restored: &[f32], h: usize, w: usize, variant_right: bool,
    tile_h: usize, tile_w: usize,
) -> Vec<f32> {
    let ph = 80.min(h);
    let pw = 240.min(w);
    if ph < 24 || pw < 80 {
        return restored.to_vec();
    }
    let mut out = restored.to_vec();
    // probe/patch = bottom-left ph x pw
    let extract = |src: &[f32]| -> Vec<f32> {
        let mut o = vec![0f32; ph * pw * 3];
        for y in 0..ph {
            for x in 0..pw {
                let si = ((h - ph + y) * w + x) * 3;
                let di = (y * pw + x) * 3;
                for c in 0..3 {
                    o[di + c] = src[si + c];
                }
            }
        }
        o
    };
    let probe = extract(inverse);
    let patch = extract(restored);
    let alpha = surface_alpha(ph, pw, variant_right);
    let nsmall = ph * pw;
    let outside_count = alpha.iter().filter(|v| **v < 0.01).count();
    if outside_count < 100 {
        return restored.to_vec();
    }
    let (probe_fit, _) = fit_polynomial_surface(&probe, ph, pw, &alpha);
    let mut low_residual = vec![0f32; nsmall];
    for c in 0..3 {
        let pplane: Vec<f32> = (0..nsmall).map(|i| probe[i * 3 + c]).collect();
        let fplane: Vec<f32> = (0..nsmall).map(|i| probe_fit[i * 3 + c]).collect();
        let pb = num::gaussian_filter(&pplane, ph, pw, 2.0);
        let fb = num::gaussian_filter(&fplane, ph, pw, 2.0);
        for i in 0..nsmall {
            low_residual[i] = low_residual[i].max((pb[i] - fb[i]).abs());
        }
    }
    let mut outside_errs: Vec<f32> = (0..nsmall).filter(|&i| alpha[i] < 0.01).map(|i| low_residual[i]).collect();
    let fit_error = num::percentile(&mut outside_errs, 85.0);
    let center = 20f32;
    let width = 4f32;
    let global_confidence = ((center - fit_error) / width).clamp(0.0, 1.0);
    let mut strength = 1f32;
    let residue_ratio = features::inverse_watermark_noise_ratio(&probe, ph, pw, false, &[], 0, 0);
    let residue_confidence = ((residue_ratio - 0.75) / 0.5).clamp(0.0, 1.0);
    strength *= residue_confidence;
    if strength <= 0.0 {
        return restored.to_vec();
    }
    // support / halo
    let bin_sup: Vec<f32> = alpha.iter().map(|v| if *v > 0.015 { 1.0 } else { 0.0 }).collect();
    let support = num::gaussian_filter(&bin_sup, ph, pw, 1.0);
    let bin_halo: Vec<f32> = alpha.iter().map(|v| if *v > 0.002 { 1.0 } else { 0.0 }).collect();
    let halo = num::gaussian_filter(&bin_halo, ph, pw, 2.0);
    let mut support: Vec<f32> = support.iter().zip(halo.iter()).map(|(s, h2)| {
        let hh = (h2 * 0.75).clamp(0.0, 1.0);
        s.clamp(0.0, 1.0).max(hh)
    }).collect();
    // structure weight
    let th = tile_h.min(h);
    let tw = tile_w.min(w);
    let mut tile = vec![0f32; th * tw * 3];
    for y in 0..th {
        for x in 0..tw {
            let si = ((h - th + y) * w + x) * 3;
            let di = (y * tw + x) * 3;
            for c in 0..3 {
                tile[di + c] = restored[si + c].round_ties_even().clamp(0.0, 255.0);
            }
        }
    }
    let sf = features::structure_features_tile(&tile, th, tw);
    let mut structure_weight = vec![0f32; nsmall];
    let y0 = if ph >= 70 { ph - 70 } else { 0 };
    let x1 = pw.min(230);
    // sub = structural[4, -70:, :230] of the tile
    for y in y0..ph {
        for x in 0..x1 {
            // map into tile coordinates: patch row y corresponds to tile row (th - ph + y)? python maps directly:
            // sub is the last-70 rows of the tile's channel4, width 230; structure_weight[y0:, :x1] = sub[-(ph-y0):, :x1]
            let sub_h = 70.min(th);
            let src_y = (th - sub_h) + (sub_h - (ph - y0)) + (y - y0);
            let si = 4 * th * tw + src_y * tw + x;
            structure_weight[y * pw + x] = if src_y < th && x < tw { sf.features[si] } else { 0.0 };
        }
    }
    if y0 > 0 {
        for y in 0..y0 {
            for x in 0..x1 {
                structure_weight[y * pw + x] = structure_weight[y0 * pw + x];
            }
        }
    }
    if x1 < pw {
        for y in 0..ph {
            for x in x1..pw {
                structure_weight[y * pw + x] = structure_weight[y * pw + x1 - 1];
            }
        }
    }
    let valid_context: Vec<f32> = alpha.iter().map(|v| if *v < 0.01 { 1.0 } else { 0.0 }).collect();
    let mut structure_context = masked_mean(&structure_weight, &valid_context, ph, pw, 31);
    structure_context = num::gaussian_filter(&structure_context, ph, pw, 1.5);
    // gradients on luminance
    let lum: Vec<f32> = (0..nsmall).map(|i| (patch[i * 3] + patch[i * 3 + 1] + patch[i * 3 + 2]) / 3.0).collect();
    let gx = num::cv2_sobel(&lum, ph, pw, 1, 0);
    let gy = num::cv2_sobel(&lum, ph, pw, 0, 1);
    let mut gradient = vec![0f32; nsmall];
    for i in 0..nsmall {
        gradient[i] = (gx[i].abs() * 0.125 + gy[i].abs() * 0.125) * valid_context[i];
    }
    let edge_risk = num::dilate_max(&gradient, ph, pw, 7, 1);
    let noise: Vec<f32> = {
        let blur = num::gaussian_filter(&lum, ph, pw, 1.2);
        lum.iter().zip(blur.iter()).map(|(a, b)| (a - b).abs()).collect()
    };
    let noise_context = masked_mean(&noise, &valid_context, ph, pw, 21);
    let mut base_confidence = vec![0f32; nsmall];
    let mut warm = vec![0f32; nsmall];
    for i in 0..nsmall {
        let ec = ((18.0 - edge_risk[i]) / 10.0).clamp(0.0, 1.0);
        let nc = ((6.0 - noise_context[i]) / 4.0).clamp(0.0, 1.0);
        base_confidence[i] = ec * nc;
        let r = patch[i * 3];
        let g = patch[i * 3 + 1];
        let b = patch[i * 3 + 2];
        warm[i] = (r - g.max(b)).max(r.min(g) - b);
    }
    let mut smooth_confidence = vec![0f32; nsmall];
    let mut warm_confidence = vec![0f32; nsmall];
    let mut local_confidence = vec![0f32; nsmall];
    let mut confidence_map = vec![0f32; nsmall];
    for i in 0..nsmall {
        smooth_confidence[i] = base_confidence[i] * structure_context[i].clamp(0.0, 1.0).sqrt();
        let wc = ((warm[i] - 80.0) / 50.0).clamp(0.0, 1.0);
        warm_confidence[i] = base_confidence[i] * wc;
        local_confidence[i] = smooth_confidence[i].max(warm_confidence[i]);
        confidence_map[i] = global_confidence.max(local_confidence[i]);
    }
    confidence_map = num::gaussian_filter(&confidence_map, ph, pw, 1.5);
    if confidence_map.iter().cloned().fold(0f32, f32::max) <= 0.0 {
        return restored.to_vec();
    }
    // masks
    let mut narrow_fill_mask: Vec<bool> = alpha.iter().map(|v| *v > 0.01).collect();
    narrow_fill_mask = num::binary_dilate(&narrow_fill_mask, ph, pw, 3, 2);
    let mut fill_mask = narrow_fill_mask.clone();
    let mut roi_window = vec![0f32; nsmall];
    let ry = if ph >= 70 { ph - 70 } else { 0 };
    let rx = pw.min(230);
    for y in ry..ph {
        for x in 0..rx {
            roi_window[y * pw + x] = 1.0;
        }
    }
    roi_window = num::gaussian_filter(&roi_window, ph, pw, 2.0);
    for v in roi_window.iter_mut() { *v = v.clamp(0.0, 1.0); }
    let mut broad_mask: Vec<bool> = (0..nsmall).map(|i| confidence_map[i] > 0.35 && roi_window[i] > 0.35).collect();
    if broad_mask.iter().any(|v| *v) {
        broad_mask = num::binary_close(&broad_mask, ph, pw, 3);
        for i in 0..nsmall {
            broad_mask[i] = broad_mask[i] && roi_window[i] > 0.2;
        }
    }
    let mut broad_components = 0usize;
    let mut broad_labels = vec![0i32; nsmall];
    if broad_mask.iter().any(|v| *v) {
        let (labels, count) = num::connected_components(&broad_mask, ph, pw);
        broad_labels = labels;
        broad_components = count;
        for i in 0..nsmall {
            fill_mask[i] = fill_mask[i] || broad_mask[i];
        }
    }
    // highpass detail
    let detail_sigma = 2.0f32;
    let mut highpass = vec![0f32; nsmall * 3];
    for c in 0..3 {
        let plane: Vec<f32> = (0..nsmall).map(|i| patch[i * 3 + c]).collect();
        let low = num::gaussian_filter(&plane, ph, pw, detail_sigma);
        for i in 0..nsmall {
            highpass[i * 3 + c] = patch[i * 3 + c] - low[i];
        }
    }
    let detail_gain: Vec<f32> = structure_context.iter().map(|v| (1.0 - v).max(0.0)).collect();
    let correction_center = 28f32;
    let correction_width = 14f32;

    let diffuse = |mask: &[bool]| -> Vec<f32> {
        let mut data_weight = vec![0f32; nsmall];
        for i in 0..nsmall {
            if mask[i] && !narrow_fill_mask[i] {
                data_weight[i] = 0.18;
            }
        }
        diffuse_fill(&patch, ph, pw, mask, &data_weight, 8.0)
    };
    let compose = |fitted: &[f32]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut corrected = vec![0f32; nsmall * 3];
        let mut magnitude = vec![0f32; nsmall];
        let mut confidence = vec![0f32; nsmall];
        for i in 0..nsmall {
            let mut maxdiff = 0f32;
            for c in 0..3 {
                let v = fitted[i * 3 + c] + highpass[i * 3 + c] * detail_gain[i];
                corrected[i * 3 + c] = v;
                let d = (v - patch[i * 3 + c]).abs();
                if d > maxdiff { maxdiff = d; }
            }
            magnitude[i] = maxdiff;
            confidence[i] = ((correction_center - maxdiff) / correction_width).clamp(0.0, 1.0);
        }
        (corrected, magnitude, confidence)
    };
    let mut fitted = diffuse(&fill_mask);
    let (mut corrected, mut correction_magnitude, mut correction_confidence) = compose(&fitted);
    let mut broad_score_map = vec![0f32; nsmall];
    let mut broad_active_mask = vec![false; nsmall];
    if broad_components > 0 {
        let mag_center = 6.0f32;
        let mag_width = 3.0f32;
        let min_score = 0.25f32;
        let min_area = 350usize;
        for label in 1..=broad_components as i32 {
            let mut area = 0usize;
            for i in 0..nsmall {
                if broad_labels[i] == label && broad_mask[i] { area += 1; }
            }
            if area < min_area { continue; }
            let mut weight_sum = 0f32;
            let mut mag_sum = 0f32;
            for i in 0..nsmall {
                if broad_labels[i] == label && broad_mask[i] {
                    let gw = roi_window[i] * confidence_map[i];
                    weight_sum += gw;
                    mag_sum += correction_magnitude[i] * gw;
                }
            }
            if weight_sum <= 1e-6 { continue; }
            let broad_magnitude = mag_sum / weight_sum;
            let component_score = ((mag_center - broad_magnitude) / mag_width).clamp(0.0, 1.0);
            if component_score >= min_score {
                for i in 0..nsmall {
                    if broad_labels[i] == label && broad_mask[i] {
                        broad_active_mask[i] = true;
                        broad_score_map[i] = component_score;
                    }
                }
            }
        }
        let any_active = broad_active_mask.iter().any(|v| *v);
        let mut new_fill = fill_mask.clone();
        if any_active {
            for i in 0..nsmall {
                new_fill[i] = narrow_fill_mask[i] || broad_active_mask[i];
            }
        } else {
            new_fill = narrow_fill_mask.clone();
        }
        if new_fill != fill_mask {
            fill_mask = new_fill;
            fitted = diffuse(&fill_mask);
            let (c2, m2, cf2) = compose(&fitted);
            corrected = c2;
            correction_magnitude = m2;
            correction_confidence = cf2;
        }
    }
    // template projection per active component
    if broad_active_mask.iter().any(|v| *v) && broad_components > 0 {
        let mut projected = corrected.clone();
        for label in 1..=broad_components as i32 {
            let mut count = 0usize;
            let mut denominator = 0f32;
            for i in 0..nsmall {
                if broad_labels[i] == label && broad_active_mask[i] && alpha[i] > 0.004 {
                    count += 1;
                    denominator += alpha[i] * alpha[i];
                }
            }
            if count < 80 || denominator <= 1e-6 { continue; }
            for c in 0..3 {
                let mut numer = 0f32;
                for i in 0..nsmall {
                    if broad_labels[i] == label && broad_active_mask[i] && alpha[i] > 0.004 {
                        let w2 = alpha[i] * alpha[i];
                        numer += (corrected[i * 3 + c] - fitted[i * 3 + c]) * w2;
                    }
                }
                let coefficient = (numer / denominator).clamp(-12.0, 12.0);
                for i in 0..nsmall {
                    if broad_labels[i] == label && broad_active_mask[i] && alpha[i] > 0.004 {
                        projected[i * 3 + c] -= coefficient * alpha[i];
                    }
                }
            }
        }
        corrected = projected;
        for i in 0..nsmall {
            let mut maxdiff = 0f32;
            for c in 0..3 {
                let d = (corrected[i * 3 + c] - patch[i * 3 + c]).abs();
                if d > maxdiff { maxdiff = d; }
            }
            correction_magnitude[i] = maxdiff;
            correction_confidence[i] = ((correction_center - maxdiff) / correction_width).clamp(0.0, 1.0);
        }
    }
    // blend
    for i in 0..nsmall {
        let mut blend2d = support[i] * confidence_map[i] * correction_confidence[i] * strength;
        if broad_score_map[i] > 0.0 {
            let broad_blend = roi_window[i] * confidence_map[i] * broad_score_map[i] * strength;
            blend2d = blend2d.max(broad_blend);
        }
        let blend = blend2d.clamp(0.0, 1.0);
        let y = i / pw;
        let x = i % pw;
        for c in 0..3 {
            let oi = ((h - ph + y) * w + x) * 3 + c;
            out[oi] = patch[i * 3 + c] * (1.0 - blend) + corrected[i * 3 + c] * blend;
        }
    }
    out
}
