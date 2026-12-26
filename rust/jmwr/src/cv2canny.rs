// exact port of cv2.Canny for 8U single channel, aperture 3, L2gradient=false:
// spatialGradient Sobel CV_16S with BORDER_REPLICATE, integer L1 magnitude,
// TG22 sector quantization NMS with cv2's exact strict/non-strict comparisons,
// then hysteresis (strong=2 propagates to weak=0 neighbors).
use crate::num::clampi;

pub fn canny_u8(img: &[u8], h: usize, w: usize, low: f32, high: f32) -> Vec<bool> {
    let lowi = low as i32;
    let highi = high as i32;
    // Sobel CV_16S, border replicate
    let mut gx = vec![0i32; h * w];
    let mut gy = vec![0i32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut sx = 0i32;
            let mut sy = 0i32;
            for ky in -1i64..=1 {
                for kx in -1i64..=1 {
                    let yy = clampi(y as i64 + ky, 0, h as i64 - 1) as usize;
                    let xx = clampi(x as i64 + kx, 0, w as i64 - 1) as usize;
                    let v = img[yy * w + xx] as i32;
                    sx += (kx as i32) * ([1, 2, 1][(ky + 1) as usize]) * v;
                    sy += (ky as i32) * ([1, 2, 1][(kx + 1) as usize]) * v;
                }
            }
            gx[y * w + x] = sx;
            gy[y * w + x] = sy;
        }
    }
    let mut mag = vec![0i32; h * w];
    for i in 0..h * w {
        mag[i] = gx[i].abs() + gy[i].abs();
    }
    // padded magnitude with forced zeros at x=-1/w and rows outside (cv2 ring buffer semantics)
    let pw = w + 2;
    let ph = h + 2;
    let mut pmag = vec![0i32; pw * ph];
    for y in 0..h {
        for x in 0..w {
            pmag[(y + 1) * pw + (x + 1)] = mag[y * w + x];
        }
    }
    let mut mapv = vec![1u8; h * w];
    let mut stack: Vec<usize> = Vec::new();
    const TG22: i32 = 13573;
    for y in 0..h {
        for x in 0..w {
            let m = mag[y * w + x];
            if m <= lowi { continue; }
            let xs = gx[y * w + x];
            let ys = gy[y * w + x];
            let ax = xs.abs();
            let ay15 = ys.abs() << 15;
            let tg22x = ax * TG22;
            let py = y + 1;
            let px = x + 1;
            let pass = if ay15 < tg22x {
                m > pmag[py * pw + px - 1] && m >= pmag[py * pw + px + 1]
            } else {
                let tg67x = tg22x + (ax << 16);
                if ay15 > tg67x {
                    m > pmag[(py - 1) * pw + px] && m >= pmag[(py + 1) * pw + px]
                } else {
                    let s: i64 = if (xs ^ ys) < 0 { -1 } else { 1 };
                    m > pmag[((py as i64 - 1) as usize) * pw + (px as i64 - s) as usize]
                        && m > pmag[((py as i64 + 1) as usize) * pw + (px as i64 + s) as usize]
                }
            };
            if pass {
                if m > highi {
                    mapv[y * w + x] = 2;
                    stack.push(y * w + x);
                } else {
                    mapv[y * w + x] = 0;
                }
            }
        }
    }
    while let Some(j) = stack.pop() {
        let cy = (j / w) as i64;
        let cx = (j % w) as i64;
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                if dy == 0 && dx == 0 { continue; }
                let ny = cy + dy;
                let nx = cx + dx;
                if ny >= 0 && ny < h as i64 && nx >= 0 && nx < w as i64 {
                    let ni = ny as usize * w + nx as usize;
                    if mapv[ni] == 0 {
                        mapv[ni] = 2;
                        stack.push(ni);
                    }
                }
            }
        }
    }
    mapv.iter().map(|v| *v == 2).collect()
}
