use crate::num;
use crate::template::{left_template, right_template, Template};

pub struct Detection {
    pub score: f32,
    pub beta: f32,
    pub watermarked: bool,
    pub dx: i32,
    pub scale: f32,
}

fn mean3(data: &[u8], w: usize, x0: usize, y0: usize, tw: usize, th: usize) -> Vec<f32> {
    // grayscale float of a tw x th window starting at (x0,y0) within row-major rgb
    let mut out = vec![0f32; tw * th];
    for y in 0..th {
        for x in 0..tw {
            let i = ((y0 + y) * w + (x0 + x)) * 3;
            out[y * tw + x] = (data[i] as f32 + data[i + 1] as f32 + data[i + 2] as f32) / 3.0;
        }
    }
    out
}

// left detection: median-background residual correlation on bottom-left roi
pub fn detect_left(data: &[u8], h: usize, w: usize, threshold: f32) -> Detection {
    let t = left_template();
    if h < t.h || w < t.w {
        return Detection { score: 0.0, beta: 0.0, watermarked: false, dx: 0, scale: 1.0 };
    }
    let x0 = 0;
    let y0 = h - t.h;
    let gray = mean3(data, w, x0, y0, t.w, t.h);
    let bg = num::median_filter_nearest(&gray, t.h, t.w, 15);
    let n = t.h * t.w;
    let mut residual = vec![0f32; n];
    let mut expected = vec![0f32; n];
    for i in 0..n {
        residual[i] = gray[i] - bg[i];
        expected[i] = t.alpha[i] * (t.color[i] - bg[i]);
    }
    let mut r = Vec::new();
    let mut e = Vec::new();
    for i in 0..n {
        if t.alpha[i] > 0.03 {
            r.push(residual[i]);
            e.push(expected[i]);
        }
    }
    if r.len() < 20 {
        return Detection { score: 0.0, beta: 0.0, watermarked: false, dx: 0, scale: 1.0 };
    }
    let std = |v: &Vec<f32>| -> f32 {
        let m = v.iter().sum::<f32>() / v.len() as f32;
        (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32).sqrt()
    };
    if std(&r) < 1e-6 || std(&e) < 1e-6 {
        return Detection { score: 0.0, beta: 0.0, watermarked: false, dx: 0, scale: 1.0 };
    }
    let mr = r.iter().sum::<f32>() / r.len() as f32;
    let me = e.iter().sum::<f32>() / e.len() as f32;
    let mut num_ = 0f32;
    let mut nr = 0f32;
    let mut ne = 0f32;
    let mut eden = 0f32;
    let mut red = 0f32;
    for i in 0..r.len() {
        let cr = r[i] - mr;
        let ce = e[i] - me;
        num_ += cr * ce;
        nr += cr * cr;
        ne += ce * ce;
        eden += e[i] * e[i];
        red += r[i] * e[i];
    }
    let denom = nr.sqrt() * ne.sqrt();
    let score = if denom == 0.0 { 0.0 } else { num_ / denom };
    let beta = if eden == 0.0 { 0.0 } else { red / eden };
    Detection { score, beta, watermarked: score >= threshold, dx: 0, scale: 1.0 }
}

// ---- right detection ----

fn shift_template(t: &Template, dx: i32) -> Template {
    if dx == 0 {
        return Template { h: t.h, w: t.w, alpha: t.alpha.clone(), color: t.color.clone() };
    }
    let n = t.h * t.w;
    let mut alpha = vec![0f32; n];
    let mut color = vec![0f32; n];
    for y in 0..t.h {
        for x in 0..t.w {
            let mut sx = x as i32 - dx;
            // np.roll semantics, then zero the wrapped edge columns
            while sx < 0 { sx += t.w as i32; }
            while sx >= t.w as i32 { sx -= t.w as i32; }
            let wrapped = if dx > 0 { (x as i32) < dx } else { x as i32 >= t.w as i32 + dx };
            if !wrapped {
                alpha[y * t.w + x] = t.alpha[y * t.w + sx as usize];
                color[y * t.w + x] = t.color[y * t.w + sx as usize];
            }
        }
    }
    Template { h: t.h, w: t.w, alpha, color }
}

// cv2.resize INTER_LINEAR exact: pixel centers aligned, scale = src/dst per axis
pub fn resize_linear(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> Vec<f32> {
    let mut out = vec![0f32; dh * dw];
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * scale_y - 0.5;
        let y0 = fy.floor() as i32;
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * scale_x - 0.5;
            let x0 = fx.floor() as i32;
            let wx = fx - x0 as f32;
            let mut acc = 0f32;
            for (dy, cy) in [(0i32, 1.0 - wy), (1i32, wy)] {
                let yy = num::clampi((y0 + dy) as i64, 0, sh as i64 - 1) as usize;
                for (dx, cx) in [(0i32, 1.0 - wx), (1i32, wx)] {
                    let xx = num::clampi((x0 + dx) as i64, 0, sw as i64 - 1) as usize;
                    acc += (cy * cx) * src[yy * sw + xx];
                }
            }
            out[y * dw + x] = acc;
        }
    }
    out
}

fn scale_template(t: &Template, scale: f32, dx: i32) -> Template {
    if (scale - 1.0).abs() < 1e-9 {
        return shift_template(t, dx);
    }
    let sw = ((t.w as f32 * scale).round_ties_even() as usize).max(8);
    let sh = ((t.h as f32 * scale).round_ties_even() as usize).max(8);
    let a = resize_linear(&t.alpha, t.h, t.w, sh, sw);
    let c = resize_linear(&t.color, t.h, t.w, sh, sw);
    let mut canvas_a = vec![0f32; t.h * t.w];
    let mut canvas_c = vec![0f32; t.h * t.w];
    let ph = sh.min(t.h);
    let pw = sw.min(t.w);
    let y0 = t.h - ph;
    let x0 = t.w - pw;
    for y in 0..ph {
        for x in 0..pw {
            canvas_a[(y0 + y) * t.w + (x0 + x)] = a[(sh - ph + y) * sw + (sw - pw + x)];
            canvas_c[(y0 + y) * t.w + (x0 + x)] = c[(sh - ph + y) * sw + (sw - pw + x)];
        }
    }
    shift_template(&Template { h: t.h, w: t.w, alpha: canvas_a, color: canvas_c }, dx)
}

fn inversion_drop_with_bg(gray: &[f32], bg: &[f32], roi_rgb: &[f32], tw: usize, th: usize, t: &Template) -> f32 {
    let mut inside_acc = 0f32;
    let mut count = 0usize;
    let n = tw * th;
    let mut mask = vec![false; n];
    for i in 0..n {
        if t.alpha[i] > 0.03 {
            mask[i] = true;
            inside_acc += (gray[i] - bg[i]).abs();
            count += 1;
        }
    }
    let inside = inside_acc / count.max(1) as f32;
    // invert
    let mut rec_gray = vec![0f32; n];
    for y in 0..th {
        for x in 0..tw {
            let i = y * tw + x;
            let a = t.alpha[i];
            let denom = (1.0 - a).max(0.15);
            let mut acc = 0f32;
            for c in 0..3 {
                let v = (roi_rgb[i * 3 + c] - a * t.color[i]) / denom;
                acc += v.clamp(0.0, 255.0);
            }
            rec_gray[i] = acc / 3.0;
        }
    }
    let bg2 = num::median_filter_nearest(&rec_gray, th, tw, 15);
    let mut acc2 = 0f32;
    let mut c2 = 0usize;
    for i in 0..n {
        if mask[i] {
            acc2 += (rec_gray[i] - bg2[i]).abs();
            c2 += 1;
        }
    }
    inside - acc2 / c2.max(1) as f32
}

pub fn fit_right(data: &[u8], h: usize, w: usize) -> (i32, f32, f32) {
    let t = right_template();
    let (th, tw) = (t.h, t.w);
    if h < th || w < tw {
        return (0, 0.0, 1.0);
    }
    let x0 = w - tw;
    let y0 = h - th;
    let gray = mean3(data, w, x0, y0, tw, th);
    // roi rgb as float
    let mut roi_rgb = vec![0f32; tw * th * 3];
    for y in 0..th {
        for x in 0..tw {
            let i = ((y0 + y) * w + (x0 + x)) * 3;
            for c in 0..3 {
                roi_rgb[(y * tw + x) * 3 + c] = data[i + c] as f32;
            }
        }
    }
    let bgcache = num::median_filter_nearest(&gray, th, tw, 15);
    let mut best = (0i32, -1e9f32, 1.0f32);
    for dx in [-4i32, 0, 4] {
        let tt = shift_template(&t, dx);
        let drop = inversion_drop_with_bg(&gray, &bgcache, &roi_rgb, tw, th, &tt);
        if drop > best.1 { best = (dx, drop, 1.0); }
    }
    let dx0 = best.0;
    for scale in [0.95f32, 1.05, 0.9, 1.1] {
        let tt = scale_template(&t, scale, dx0);
        let drop = inversion_drop_with_bg(&gray, &bgcache, &roi_rgb, tw, th, &tt);
        if drop > best.1 { best = (dx0, drop, scale); }
    }
    let s0 = best.2;
    for dx in [dx0 - 2, dx0 + 2] {
        let tt = scale_template(&t, s0, dx);
        let drop = inversion_drop_with_bg(&gray, &bgcache, &roi_rgb, tw, th, &tt);
        if drop > best.1 { best = (dx, drop, s0); }
    }
    best
}

pub fn detect_right(data: &[u8], h: usize, w: usize) -> Detection {
    let t = right_template();
    if h < t.h || w < t.w {
        return Detection { score: 0.0, beta: 0.0, watermarked: false, dx: 0, scale: 1.0 };
    }
    let (dx, drop, scale) = fit_right(data, h, w);
    Detection { score: drop / 4.0, beta: drop, watermarked: drop > 2.0, dx, scale }
}

pub fn scale_template_pub(t: &Template, scale: f32, dx: i32) -> Template {
    scale_template(t, scale, dx)
}
