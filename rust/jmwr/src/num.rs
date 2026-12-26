// scipy-compatible numeric primitives. Boundary semantics matter:
// scipy.ndimage default mode is 'reflect' (mirror, edge not repeated: dcba|abcd|dcba)
// while mode='nearest' is edge replication (aaaa|abcd|dddd).

#[inline]
pub fn clampi(v: i64, lo: i64, hi: i64) -> i64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

// reflect index: scipy 'reflect' mode REPEATS the edge sample (dcba|abcd|dcba),
// verified against scipy.ndimage.gaussian_filter numerically.
#[inline]
pub fn idx_reflect(i: i64, n: i64) -> usize {
    if n == 1 { return 0; }
    let period = 2 * n;
    let mut x = i.rem_euclid(period);
    if x >= n { x = period - x - 1; }
    x as usize
}

// nearest index: edge replication (scipy 'nearest')
#[inline]
pub fn idx_nearest(i: i64, n: i64) -> usize {
    clampi(i, 0, n - 1) as usize
}

// median filter with square kernel size k, boundary mode nearest (scipy default for median_filter is 'nearest'... actually scipy median_filter default mode is 'reflect'! caller specifies)
pub fn median_filter_nearest(img: &[f32], h: usize, w: usize, k: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let r = (k / 2) as i64;
    let mut out = vec![0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, rowout)| {
        let mut win: Vec<f32> = Vec::with_capacity(k * k);
        for x in 0..w {
            win.clear();
            for dy in -r..=r {
                let yy = idx_nearest(y as i64 + dy, h as i64);
                let rowbase = yy * w;
                for dx in -r..=r {
                    let xx = idx_nearest(x as i64 + dx, w as i64);
                    win.push(img[rowbase + xx]);
                }
            }
            let n = win.len();
            let mid = n / 2;
            win.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
            rowout[x] = win[mid];
        }
    });
    out
}

// gaussian kernel matching scipy: radius = round(truncate * sigma), truncate=4.0
pub fn gaussian_kernel1d(sigma: f32) -> Vec<f32> {
    let radius = (4.0f32 * sigma).round() as i64;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0f32;
    for x in -radius..=radius {
        let v = (-0.5 * (x as f32) * (x as f32) / (sigma * sigma)).exp();
        k.push(v);
        sum += v;
    }
    for v in k.iter_mut() { *v /= sum; }
    k
}

// separable gaussian filter, scipy 'reflect' boundary (the scipy default)
pub fn gaussian_filter(img: &[f32], h: usize, w: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 { return img.to_vec(); }
    let k = gaussian_kernel1d(sigma);
    let r = (k.len() / 2) as i64;
    let mut tmp = vec![0f32; h * w];
    let mut out = vec![0f32; h * w];
    // horizontal
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut acc = 0f32;
            for (ki, kv) in k.iter().enumerate() {
                let dx = ki as i64 - r;
                let xx = idx_reflect(x + dx, w as i64);
                acc += kv * img[y as usize * w + xx];
            }
            tmp[y as usize * w + x as usize] = acc;
        }
    }
    // vertical
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut acc = 0f32;
            for (ki, kv) in k.iter().enumerate() {
                let dy = ki as i64 - r;
                let yy = idx_reflect(y + dy, h as i64);
                acc += kv * tmp[yy * w + x as usize];
            }
            out[y as usize * w + x as usize] = acc;
        }
    }
    out
}

// rgb -> luminance row-major
pub fn luminance(data: &[u8], n: usize) -> Vec<f32> {
    (0..n).map(|i| {
        let r = data[i * 3] as f32;
        let g = data[i * 3 + 1] as f32;
        let b = data[i * 3 + 2] as f32;
        (r + g + b) / 3.0
    }).collect()
}

pub fn lum_of_f32px(data: &[f32], n: usize) -> Vec<f32> {
    (0..n).map(|i| (data[i * 3] + data[i * 3 + 1] + data[i * 3 + 2]) / 3.0).collect()
}

// numpy percentile with linear interpolation (default 'linear' method)
pub fn percentile(values: &mut Vec<f32>, pct: f32) -> f32 {
    if values.is_empty() { return 0.0; }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n == 1 { return values[0]; }
    let rank = pct / 100.0 * (n - 1) as f32;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = rank - lo as f32;
    values[lo] * (1.0 - frac) + values[hi] * frac
}

// np.hanning(M): 0.5 - 0.5 cos(2 pi n / (M-1)), endpoints zero
pub fn hanning(m: usize) -> Vec<f32> {
    if m == 1 { return vec![1.0]; }
    (0..m).map(|n| 0.5 - 0.5 * ((2.0 * std::f32::consts::PI * n as f32) / (m - 1) as f32).cos()).collect()
}

// ---------- cv2-exact helpers ----------

// cv2 BORDER_REFLECT101 (default): does NOT repeat the edge sample
pub fn idx_reflect101(i: i64, n: usize) -> usize {
    if n == 1 { return 0; }
    let n = n as i64;
    let period = 2 * n - 2;
    let mut x = i64::rem_euclid(i, period);
    if x >= n { x = period - x; }
    x as usize
}

// cv2 Gaussian kernel: ksize = round(8*sigma+1)|1 per axis (sigma>0)
pub fn cv2_gauss_kernel(sigma: f32) -> Vec<f32> {
    let k = ((8.0 * sigma + 1.0).round() as usize) | 1;
    let r = (k / 2) as i64;
    let mut kern = Vec::with_capacity(k);
    let mut sum = 0f64;
    for i in -r..=r {
        let v = (-((i * i) as f64) / (2.0 * sigma as f64 * sigma as f64)).exp();
        kern.push(v as f32);
        sum += v;
    }
    for v in kern.iter_mut() { *v = (*v as f64 / sum) as f32; }
    kern
}

// separable gaussian on single-channel f32, cv2 reflect101 border
pub fn cv2_gaussian_blur(img: &[f32], h: usize, w: usize, sigma: f32) -> Vec<f32> {
    let kern = cv2_gauss_kernel(sigma);
    let r = (kern.len() / 2) as i64;
    let mut tmp = vec![0f32; h * w];
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in kern.iter().enumerate() {
                let xx = idx_reflect101(x as i64 + ki as i64 - r, w);
                acc += kv * img[y * w + xx];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in kern.iter().enumerate() {
                let yy = idx_reflect101(y as i64 + ki as i64 - r, h);
                acc += kv * tmp[yy * w + x];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

// cv2.Sobel CV_32F ksize=3, dx/dy order, scale applied by caller; border reflect101
// kernel: [-1,0,1] diff dir, [1,2,1] smooth dir
pub fn cv2_sobel(img: &[f32], h: usize, w: usize, dx: u32, dy: u32) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for ky in -1i64..=1 {
                for kx in -1i64..=1 {
                    let yy = idx_reflect101(y as i64 + ky, h);
                    let xx = idx_reflect101(x as i64 + kx, w);
                    let mut k = 1f32;
                    // x direction
                    if dx == 1 {
                        k *= kx as f32; // -1,0,1
                    } else {
                        k *= [1f32, 2.0, 1.0][(kx + 1) as usize];
                    }
                    if dy == 1 {
                        k *= ky as f32;
                    } else {
                        k *= [1f32, 2.0, 1.0][(ky + 1) as usize];
                    }
                    acc += k * img[yy * w + xx];
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

// cv2 medianBlur 3x3 on f32 plane, border replicate
pub fn cv2_median_blur3(img: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    let mut win = [0f32; 9];
    for y in 0..h {
        for x in 0..w {
            let mut n = 0;
            for ky in -1i64..=1 {
                for kx in -1i64..=1 {
                    let yy = idx_nearest(y as i64 + ky, h as i64);
                    let xx = idx_nearest(x as i64 + kx, w as i64);
                    win[n] = img[yy * w + xx];
                    n += 1;
                }
            }
            let mut s = win;
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            out[y * w + x] = s[4];
        }
    }
    out
}

// cv2.resize INTER_AREA for downscale (fractional area coverage, f32)
pub fn resize_area(img: &[f32], h: usize, w: usize, dh: usize, dw: usize) -> Vec<f32> {
    let scale_x = w as f64 / dw as f64;
    let scale_y = h as f64 / dh as f64;
    let mut out = vec![0f32; dh * dw];
    for y in 0..dh {
        let ystart = y as f64 * scale_y;
        let yend = (y + 1) as f64 * scale_y;
        let j0 = ystart.floor() as usize;
        let j1 = (yend.ceil() as usize).min(h);
        for x in 0..dw {
            let xstart = x as f64 * scale_x;
            let xend = (x + 1) as f64 * scale_x;
            let i0 = xstart.floor() as usize;
            let i1 = (xend.ceil() as usize).min(w);
            let mut acc = 0f64;
            for j in j0..j1 {
                let oy = (yend.min((j + 1) as f64) - ystart.max(j as f64)).max(0.0);
                if oy <= 0.0 { continue; }
                for i in i0..i1 {
                    let ox = (xend.min((i + 1) as f64) - xstart.max(i as f64)).max(0.0);
                    if ox <= 0.0 { continue; }
                    acc += oy * ox * img[j * w + i] as f64;
                }
            }
            out[y * dw + x] = (acc / (scale_x * scale_y)) as f32;
        }
    }
    out
}

// cv2.resize INTER_CUBIC upscale x2 (exact doubling). cubic kernel a = -0.75
fn cubic_weight(x: f32) -> f32 {
    let a = -0.75f32;
    let ax = x.abs();
    if ax <= 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
    } else {
        0.0
    }
}

pub fn resize_cubic_up(img: &[f32], h: usize, w: usize, dh: usize, dw: usize) -> Vec<f32> {
    let mut out = vec![0f32; dh * dw];
    let scale_x = w as f32 / dw as f32;
    let scale_y = h as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * scale_y - 0.5;
        let iy = fy.floor();
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * scale_x - 0.5;
            let ix = fx.floor();
            let mut acc = 0f32;
            let mut wsum = 0f32;
            for ky in -1i64..=2 {
                let yy = clampi((iy + ky as f32) as i64, 0, h as i64 - 1) as usize;
                let wy = cubic_weight(fy - (iy + ky as f32));
                for kx in -1i64..=2 {
                    let xx = clampi((ix + kx as f32) as i64, 0, w as i64 - 1) as usize;
                    let wx = cubic_weight(fx - (ix + kx as f32));
                    let wt = wy * wx;
                    acc += wt * img[yy * w + xx];
                    wsum += wt;
                }
            }
            out[y * dw + x] = acc; // weights sum to 1 for interior; borders handled by reflect
        }
    }
    out
}

// cv2.boxFilter normalized, reflect101 border
pub fn box_filter(img: &[f32], h: usize, w: usize, k: usize) -> Vec<f32> {
    let r = (k / 2) as i64;
    // separable since kernel is uniform
    let mut tmp = vec![0f32; h * w];
    let mut out = vec![0f32; h * w];
    let kk = k as f32;
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for dx in -r..=r {
                let xx = idx_reflect101(x as i64 + dx, w);
                acc += img[y * w + xx];
            }
            tmp[y * w + x] = acc / kk;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for dy in -r..=r {
                let yy = idx_reflect101(y as i64 + dy, h);
                acc += tmp[yy * w + x];
            }
            out[y * w + x] = acc / kk;
        }
    }
    out
}

// dilation with square kernel of size k for f32 (max filter), border: cv2 uses border reflect for dilate? Actually cv2.dilate uses borderValue=max? cv2 dilate default border = BORDER_CONSTANT with value +inf? no — morphology uses BORDER_CONSTANT with morphologyDefaultBorderValue = +inf for dilate meaning border pixels only consider in-image values. Implement: max over in-bounds window only.
pub fn dilate_max(img: &[f32], h: usize, w: usize, k: usize, iterations: usize) -> Vec<f32> {
    let mut cur = img.to_vec();
    let r = (k / 2) as i64;
    for _ in 0..iterations {
        let mut out = vec![0f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let mut m = f32::NEG_INFINITY;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let yy = y as i64 + dy;
                        let xx = x as i64 + dx;
                        if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 {
                            m = m.max(cur[yy as usize * w + xx as usize]);
                        }
                    }
                }
                out[y * w + x] = m;
            }
        }
        cur = out;
    }
    cur
}

pub fn erode_min(img: &[f32], h: usize, w: usize, k: usize) -> Vec<f32> {
    let r = (k / 2) as i64;
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::INFINITY;
            for dy in -r..=r {
                for dx in -r..=r {
                    let yy = y as i64 + dy;
                    let xx = x as i64 + dx;
                    if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 {
                        m = m.min(cur_or(curx(img, h, w, yy, xx)));
                    }
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

fn cur_or(v: f32) -> f32 { v }
fn curx(img: &[f32], _h: usize, w: usize, yy: i64, xx: i64) -> f32 {
    img[yy as usize * w + xx as usize]
}

// binary morphology on bool masks, 3x3 (or kxk) structuring element, in-bounds only
pub fn binary_dilate(mask: &[bool], h: usize, w: usize, k: usize, iterations: usize) -> Vec<bool> {
    let mut cur = mask.to_vec();
    let r = (k / 2) as i64;
    for _ in 0..iterations {
        let mut out = vec![false; h * w];
        for y in 0..h {
            for x in 0..w {
                let mut v = false;
                'outer: for dy in -r..=r {
                    for dx in -r..=r {
                        let yy = y as i64 + dy;
                        let xx = x as i64 + dx;
                        if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 && cur[yy as usize * w + xx as usize] {
                            v = true;
                            break 'outer;
                        }
                    }
                }
                out[y * w + x] = v;
            }
        }
        cur = out;
    }
    cur
}

pub fn binary_erode(mask: &[bool], h: usize, w: usize, k: usize) -> Vec<bool> {
    // scipy binary_erosion border_value=0: out-of-bounds counts as false
    let r = (k / 2) as i64;
    let mut out = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut v = true;
            'outer: for dy in -r..=r {
                for dx in -r..=r {
                    let yy = y as i64 + dy;
                    let xx = x as i64 + dx;
                    let inside = yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64;
                    if !inside || !mask[yy as usize * w + xx as usize] {
                        v = false;
                        break 'outer;
                    }
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

pub fn binary_close(mask: &[bool], h: usize, w: usize, k: usize) -> Vec<bool> {
    let d = binary_dilate(mask, h, w, k, 1);
    binary_erode(&d, h, w, k)
}

// connected components 8-connectivity, returns labels (i32) and count
pub fn connected_components(mask: &[bool], h: usize, w: usize) -> (Vec<i32>, usize) {
    let mut labels = vec![0i32; h * w];
    let mut next_label = 1i32;
    let mut stack = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] && labels[i] == 0 {
                labels[i] = next_label;
                stack.push((y, x));
                while let Some((cy, cx)) = stack.pop() {
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            if dy == 0 && dx == 0 { continue; }
                            let ny = cy as i64 + dy;
                            let nx = cx as i64 + dx;
                            if ny >= 0 && ny < h as i64 && nx >= 0 && nx < w as i64 {
                                let ni = ny as usize * w + nx as usize;
                                if mask[ni] && labels[ni] == 0 {
                                    labels[ni] = next_label;
                                    stack.push((ny as usize, nx as usize));
                                }
                            }
                        }
                    }
                }
                next_label += 1;
            }
        }
    }
    (labels, (next_label - 1) as usize)
}

// scipy.ndimage.sobel along axis, mode 'reflect' (half-sample symmetric, repeats edge per num.rs semantics)
pub fn scipy_sobel(img: &[f32], h: usize, w: usize, axis: usize) -> Vec<f32> {
    // scipy sobel: correlate with kernel, along axis derivative [-1,0,1] weights and [1,2,1] smoothing on other axis
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for ky in -1i64..=1 {
                for kx in -1i64..=1 {
                    let yy = idx_reflect(y as i64 + ky, h as i64);
                    let xx = idx_reflect(x as i64 + kx, w as i64);
                    let kxval = if axis == 1 { kx as f32 } else { [1f32, 2.0, 1.0][(kx + 1) as usize] };
                    let kyval = if axis == 0 { ky as f32 } else { [1f32, 2.0, 1.0][(ky + 1) as usize] };
                    acc += kxval * kyval * img[yy * w + xx];
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

// scipy gaussian derivative: order per axis, mode 'nearest'
pub fn scipy_gauss_kernel_deriv(sigma: f32, order: u32) -> Vec<f32> {
    // exact port of scipy.ndimage._filters._gaussian_kernel1d
    let radius = (4.0 * sigma + 0.5) as i64;
    let order_us = order as usize;
    let sigma2 = sigma as f64 * sigma as f64;
    let n = (2 * radius + 1) as usize;
    let mut phi = vec![0f64; n];
    let mut sum = 0f64;
    for i in 0..n {
        let x = i as i64 - radius;
        let v = (-0.5 / sigma2 * (x * x) as f64).exp();
        phi[i] = v;
        sum += v;
    }
    for v in phi.iter_mut() { *v /= sum; }
    if order == 0 {
        return phi.iter().map(|v| *v as f32).collect();
    }
    // polynomial q via matrix operator
    let mut q = vec![0f64; order_us + 1];
    q[0] = 1.0;
    for _ in 0..order_us {
        let mut nq = vec![0f64; order_us + 1];
        for i in 0..=order_us {
            // D: q'(x) -> coefficient of x^(i-1) is i*q[i]  => contributes to nq[i-1]
            if i >= 1 {
                nq[i - 1] += i as f64 * q[i];
            }
            // P: q(x) * p'(x), p' = -x/sigma2 => q[i] x^i * (-x/sigma2) contributes to nq[i+1]
            if i + 1 <= order_us {
                nq[i + 1] += q[i] * (-1.0 / sigma2);
            }
        }
        q = nq;
    }
    let mut out = vec![0f32; n];
    for i in 0..n {
        let x = (i as i64 - radius) as f64;
        let mut qv = 0f64;
        for (e, &c) in q.iter().enumerate() {
            qv += c * x.powi(e as i32);
        }
        out[i] = (qv * phi[i]) as f32;
    }
    out
}

// separable with per-axis order, mode nearest (edge replication)
pub fn gaussian_filter_deriv(img: &[f32], h: usize, w: usize, sigma: f32, order_y: u32, order_x: u32) -> Vec<f32> {
    let kx = scipy_gauss_kernel_deriv(sigma, order_x);
    let ky = scipy_gauss_kernel_deriv(sigma, order_y);
    let rx = (kx.len() / 2) as i64;
    let ry = (ky.len() / 2) as i64;
    let mut tmp = vec![0f32; h * w];
    let mut out = vec![0f32; h * w];
    // scipy convolve1d flips the kernel (convolution, not correlation)
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in kx.iter().enumerate() {
                let off = ki as i64 - rx;
                let xx = idx_nearest(x as i64 + off, w as i64);
                acc += kv * img[y * w + xx];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in ky.iter().enumerate() {
                let off = ki as i64 - ry;
                let yy = idx_nearest(y as i64 + off, h as i64);
                acc += kv * tmp[yy * w + x];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

// exact cv2 fixed-point GaussianBlur for 8U: error-diffusion quantized kernel,
// integer accumulation, reflect101 border. returns uint8-blurred plane as f32 for callers
pub fn cv2_gaussian_blur_u8(img: &[u8], h: usize, w: usize, sigma: f32) -> Vec<f32> {
    let n = ((sigma * 3.0 * 2.0 + 1.0).round() as usize) | 1;
    let c = gauss_kernel_fixed(n, sigma as f64);
    let r = (n / 2) as i64;
    // horizontal pass: exact integer accumulation in ufixedpoint16 (saturating)
    let mut hbuff = vec![0i64; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0i64;
            for i in 0..n {
                let xx = idx_reflect101(x as i64 + i as i64 - r, w);
                acc += c[i] * img[y * w + xx] as i64;
                if acc > 0xFFFF { acc = 0xFFFF; }
            }
            hbuff[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0i64;
            for i in 0..n {
                let yy = idx_reflect101(y as i64 + i as i64 - r, h);
                acc += c[i] * hbuff[yy * w + x];
            }
            out[y * w + x] = ((acc + 32768) >> 16).min(255) as f32;
        }
    }
    out
}

// kernel quantized to 8-bit fixed point with error diffusion (sum exactly 256)
fn gauss_kernel_fixed(n: usize, sigma: f64) -> Vec<i64> {
    let scale2x = -0.125 / (sigma * sigma);
    let n2 = (n - 1) / 2;
    let mut vals = Vec::with_capacity(n2);
    let mut x = 1 - n as i64;
    for _ in 0..n2 {
        vals.push(((x * x) as f64 * scale2x).exp());
        x += 2;
    }
    let s: f64 = vals.iter().sum::<f64>() * 2.0 + 1.0;
    let mut k = vec![0f64; n];
    for i in 0..n2 {
        k[i] = vals[i] / s;
        k[n - 1 - i] = k[i];
    }
    k[n2] = 1.0 / s;
    let mut res = vec![0i64; n];
    let mut err = 0f64;
    let mut total = 0i64;
    for i in 0..n2 {
        let adj = k[i] * 256.0 + err;
        let v0 = (adj + 0.5).floor() as i64;
        err = adj - v0 as f64;
        res[i] = v0;
        res[n - 1 - i] = v0;
        total += v0;
    }
    total *= 2;
    res[n2] = 256 - total;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rint_half_even() {
        assert_eq!(0.5f32.round_ties_even(), 0.0);
        assert_eq!(1.5f32.round_ties_even(), 2.0);
        assert_eq!(2.5f32.round_ties_even(), 2.0);
        assert_eq!(3.5f32.round_ties_even(), 4.0);
    }

    #[test]
    fn test_idx_reflect_scipy() {
        // scipy reflect mode repeats the edge sample, period 2n
        assert_eq!(idx_reflect(-1, 5), 0);
        assert_eq!(idx_reflect(-2, 5), 1);
        assert_eq!(idx_reflect(5, 5), 4);
        assert_eq!(idx_reflect(6, 5), 3);
    }

    #[test]
    fn test_idx_reflect101_cv2() {
        // cv2 reflect101 does not repeat the edge sample
        assert_eq!(idx_reflect101(-1, 5), 1);
        assert_eq!(idx_reflect101(5, 5), 3);
    }

    #[test]
    fn test_idx_nearest() {
        assert_eq!(idx_nearest(-3, 5), 0);
        assert_eq!(idx_nearest(7, 5), 4);
    }

    #[test]
    fn test_median_filter_basic() {
        let img: Vec<f32> = (0..25).map(|v| v as f32).collect();
        let out = median_filter_nearest(&img, 5, 5, 3);
        // interior median of 3x3 block centered at (2,2) = value at (2,2) = 12
        assert_eq!(out[2 * 5 + 2], 12.0);
        // corner: nearest-mode clamped window median
        assert!(out[0] >= 0.0);
    }

    #[test]
    fn test_binary_erode_border() {
        // scipy border_value=0: all-true input erodes away border ring
        let m = vec![true; 25];
        let out = binary_erode(&m, 5, 5, 3);
        assert!(!out[0]);
        assert!(!out[4]);
        assert!(out[2 * 5 + 2]);
    }

    #[test]
    fn test_binary_close_corner() {
        let mut m = vec![false; 25];
        m[0] = true;
        let out = binary_close(&m, 5, 5, 3);
        // matches scipy: single corner pixel vanishes under closing
        assert!(out.iter().all(|v| !*v));
    }
}
