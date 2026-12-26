// Full inference pipeline: inverse alpha + student network + surface correction + gates.
use crate::num;
use crate::detect;
use crate::features;
use crate::surface;
use crate::template::{left_template, right_template, Template};

const TILE_H: usize = 112;
const TILE_W: usize = 256;
const IN_CHANNELS: usize = 29;

pub struct FeatureArrays {
    pub feat: Vec<f32>, // 5 x TILE_H x TILE_W
    pub gate: Vec<f32>, // TILE_H x TILE_W
}

pub fn feature_arrays(variant_right: bool) -> FeatureArrays {
    let t = if variant_right { right_template() } else { left_template() };
    let th = t.h;
    let tw = t.w;
    let mut feat = vec![0f32; 5 * 112 * 256];
    let mut alpha_full = vec![0f32; 112 * 256];
    for y in 0..th.min(112) {
        for x in 0..tw.min(256) {
            alpha_full[(112 - th + y) * 256 + x] = t.alpha[y * t.w + x];
            feat[0 * 112 * 256 + (112 - th + y) * 256 + x] = t.alpha[y * t.w + x];
        }
    }
    let gx = num::scipy_sobel(&alpha_full, 112, 256, 1);
    let gy = num::scipy_sobel(&alpha_full, 112, 256, 0);
    for i in 0..112 * 256 {
        feat[1 * 112 * 256 + i] = (gx[i] * gx[i] + gy[i] * gy[i]).sqrt();
    }
    // support dilated 8 iterations 3x3, in template space then placed
    let mut sup = vec![false; th * tw];
    for i in 0..th * tw {
        sup[i] = t.alpha[i] > 0.002;
    }
    let sup = num::binary_dilate(&sup, th, tw, 3, 8);
    let mut gatefull = vec![0f32; 112 * 256];
    for y in 0..th.min(112) {
        for x in 0..tw.min(256) {
            let v = if sup[y * tw + x] { 1.0 } else { 0.0 };
            feat[2 * 112 * 256 + (112 - th + y) * 256 + x] = v;
            gatefull[(112 - th + y) * 256 + x] = v;
        }
    }
    for y in 0..112 {
        for x in 0..256 {
            feat[3 * 112 * 256 + y * 256 + x] = y as f32 / 111.0 * 2.0 - 1.0;
            feat[4 * 112 * 256 + y * 256 + x] = x as f32 / 255.0 * 2.0 - 1.0;
        }
    }
    let gate = num::gaussian_filter(&gatefull, 112, 256, 0.8);
    let gate: Vec<f32> = gate.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    FeatureArrays { feat, gate }
}

// inverse alpha for left template, passes times
pub fn inverse_alpha(arr: &[u8], h: usize, w: usize, passes: u32) -> Vec<f32> {
    let t = left_template();
    let mut out: Vec<f32> = arr.iter().map(|v| *v as f32).collect();
    let th = t.h.min(h);
    let tw = t.w.min(w);
    let passes = passes.max(1);
    for y in 0..th {
        for x in 0..tw {
            let i = ((h - th + y) * w + x) * 3;
            let ti = (t.h - th + y) * t.w + x;
            let a = 1.0 - (1.0 - t.alpha[ti]).powi(passes as i32);
            let denom = (1.0 - a).max(1e-5);
            for c in 0..3 {
                let v = (arr[i + c] as f32 - a * t.color[ti]) / denom;
                out[i + c] = v.clamp(0.0, 255.0);
            }
        }
    }
    out
}

pub fn inverse_alpha_right(arr: &[u8], h: usize, w: usize, dx: i32, scale: f32) -> Vec<f32> {
    let base = right_template();
    let t = scaled_template(&base, scale, dx);
    let mut out: Vec<f32> = arr.iter().map(|v| *v as f32).collect();
    let th = t.h.min(h);
    let tw = t.w.min(w);
    for y in 0..th {
        for x in 0..tw {
            let i = ((h - th + y) * w + (w - tw + x)) * 3;
            let ti = y * t.w + x;
            let a = t.alpha[ti];
            let denom = (1.0 - a).max(0.15);
            for c in 0..3 {
                let v = (arr[i + c] as f32 - a * t.color[ti]) / denom;
                out[i + c] = v.clamp(0.0, 255.0);
            }
        }
    }
    out
}

pub fn scaled_template(t: &Template, scale: f32, dx: i32) -> Template {
    // reuse detect.rs implementation
    crate::detect::scale_template_pub(t, scale, dx)
}

// adaptive inversion: repeat detect passes up to 3
pub fn inverse_alpha_adaptive(arr: &[u8], h: usize, w: usize) -> Vec<f32> {
    let mut recovered = inverse_alpha(arr, h, w, 1);
    let mut passes = 1u32;
    while passes < 3 {
        // detect on rounded recovered
        let ru8: Vec<u8> = recovered.iter().map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8).collect();
        let score = detect::detect_left(&ru8, h, w, 0.3).score;
        if score < 0.4 {
            break;
        }
        passes += 1;
        recovered = inverse_alpha(arr, h, w, passes);
    }
    recovered
}

fn copy_border_reflect(img: &[u8], h: usize, w: usize, pad_top: usize, pad_right: usize, th: usize, tw: usize) -> Vec<u8> {
    // cv2 BORDER_REFLECT (reflect101): out is th x tw, source at bottom-left
    let mut out = vec![0u8; th * tw * 3];
    for y in 0..th {
        for x in 0..tw {
            let sy = y as i64 - pad_top as i64;
            let sx = x as i64;
            // reflect101 semantics on source dims
            let ry = if h == 1 { 0 } else {
                let period = 2 * h as i64 - 2;
                let mut z = sy.rem_euclid(period);
                if z >= h as i64 { z = period - z; }
                z as usize
            };
            let rx = if w == 1 { 0 } else {
                let period = 2 * w as i64 - 2;
                let mut z = sx.rem_euclid(period);
                if z >= w as i64 { z = period - z; }
                z as usize
            };
            for c in 0..3 {
                out[(y * tw + x) * 3 + c] = img[(ry * w + rx) * 3 + c];
            }
        }
    }
    out
}

pub type Plan = tract_onnx::prelude::SimplePlan<tract_onnx::prelude::TypedFact, Box<dyn tract_onnx::prelude::TypedOp>, tract_onnx::prelude::Graph<tract_onnx::prelude::TypedFact, Box<dyn tract_onnx::prelude::TypedOp>>>;

pub struct OnnxModels {
    pub left: Option<Plan>,
    pub right: Option<Plan>,
}

fn load_one(path: &str) -> Plan {
    use tract_onnx::prelude::*;
    tract_onnx::onnx()
        .model_for_path(path)
        .unwrap()
        .with_input_fact(0, f32::fact([1, 29, 112, 256]).into())
        .unwrap()
        .into_optimized()
        .unwrap()
        .into_runnable()
        .unwrap()
}

pub fn load_models() -> OnnxModels {
    OnnxModels { left: None, right: None }
}

impl OnnxModels {
    pub fn get(&mut self, variant_right: bool) -> &Plan {
        if variant_right {
            if self.right.is_none() {
                self.right = Some(load_one(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/student_right_full.onnx")));
            }
            self.right.as_ref().unwrap()
        } else {
            if self.left.is_none() {
                self.left = Some(load_one(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/student_full.onnx")));
            }
            self.left.as_ref().unwrap()
        }
    }
}

// correct_with_student: observed/recovered rgb f32 interleaved h x w crop; returns corrected f32
// prepare the 29-channel network input for a crop. returns (inp, crop_h, crop_w, pad_top, noise_ratio)
pub fn prepare_input(
    observed: &[f32],
    recovered: &[f32],
    h: usize,
    w: usize,
    variant_right: bool,
) -> (Vec<f32>, usize, usize, usize, f32) {
    let probe_h = 112.min(h);
    let probe_w = 256.min(w);
    let mut probe = vec![0f32; probe_h * probe_w * 3];
    for y in 0..probe_h {
        for x in 0..probe_w {
            let si = ((h - probe_h + y) * w + x) * 3;
            let di = (y * probe_w + x) * 3;
            for c in 0..3 {
                probe[di + c] = recovered[si + c];
            }
        }
    }
    let (rt, rth, rtw) = {
        let t = right_template();
        (t.alpha.clone(), t.h, t.w)
    };
    let noise_ratio = features::inverse_watermark_noise_ratio(&probe, probe_h, probe_w, variant_right, &rt, rth, rtw);
    let crop_h = TILE_H.min(h);
    let crop_w = TILE_W.min(w);
    let mut crop_u8 = vec![0u8; crop_h * crop_w * 3];
    let mut obcrop_u8 = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + x) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop_u8[di + c] = recovered[si + c].round_ties_even().clamp(0.0, 255.0) as u8;
                obcrop_u8[di + c] = observed[si + c].round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let pad_top = TILE_H - crop_h;
    let pad_right = TILE_W - crop_w;
    let (crop_pad, obcrop_pad) = if pad_top > 0 || pad_right > 0 {
        (copy_border_reflect(&crop_u8, crop_h, crop_w, pad_top, pad_right, TILE_H, TILE_W),
         copy_border_reflect(&obcrop_u8, crop_h, crop_w, pad_top, pad_right, TILE_H, TILE_W))
    } else {
        (crop_u8.clone(), obcrop_u8.clone())
    };
    let cropf: Vec<f32> = crop_pad.iter().map(|v| *v as f32).collect();
    let surf_corrected = surface::smooth_surface_correction(&cropf, &cropf, TILE_H, TILE_W, variant_right, TILE_H, TILE_W);
    let cropf32: Vec<f32> = crop_pad.iter().map(|v| *v as f32).collect();
    let sf = features::structure_features_tile(&cropf32, TILE_H, TILE_W);
    let nf = features::compression_noise_features_tile(&cropf32, TILE_H, TILE_W);
    let fa = feature_arrays(variant_right);
    let mut inp = vec![0f32; IN_CHANNELS * TILE_H * TILE_W];
    let npix = TILE_H * TILE_W;
    for i in 0..npix {
        for c in 0..3 {
            inp[c * npix + i] = obcrop_pad[i * 3 + c] as f32 / 255.0;
            inp[(3 + c) * npix + i] = crop_pad[i * 3 + c] as f32 / 255.0;
        }
        for c in 0..5 {
            inp[(6 + c) * npix + i] = fa.feat[c * npix + i];
        }
        for c in 0..5 {
            inp[(11 + c) * npix + i] = sf.features[c * npix + i];
        }
        for c in 0..6 {
            inp[(16 + c) * npix + i] = nf[c * npix + i];
        }
    }
    let phase = (h % 16) as f32;
    for y in 0..TILE_H {
        let yy = y as f32;
        for x in 0..TILE_W {
            let i = y * TILE_W + x;
            inp[22 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 8.0).sin();
            inp[23 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 8.0).cos();
            inp[24 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 16.0).sin();
            inp[25 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 16.0).cos();
        }
    }
    for i in 0..npix {
        for c in 0..3 {
            let sv = surf_corrected[i * 3 + c].round_ties_even().clamp(0.0, 255.0);
            inp[(26 + c) * npix + i] = sv / 255.0;
        }
    }
    (inp, crop_h, crop_w, pad_top, noise_ratio)
}

pub fn correct_with_student(
    models: &mut OnnxModels,
    observed: &[f32],
    recovered: &[f32],
    h: usize,
    w: usize,
    variant_right: bool,
) -> Vec<f32> {
    // noise ratio probe for attenuation
    let probe_h = 112.min(h);
    let probe_w = 256.min(w);
    let mut probe = vec![0f32; probe_h * probe_w * 3];
    for y in 0..probe_h {
        for x in 0..probe_w {
            let si = ((h - probe_h + y) * w + x) * 3;
            let di = (y * probe_w + x) * 3;
            for c in 0..3 {
                probe[di + c] = recovered[si + c];
            }
        }
    }
    let (rt, rth, rtw) = {
        let t = right_template();
        (t.alpha.clone(), t.h, t.w)
    };
    let noise_ratio = features::inverse_watermark_noise_ratio(&probe, probe_h, probe_w, variant_right, &rt, rth, rtw);

    // prepare input tile: bottom-left crop of rounded recovered/observed
    let crop_h = TILE_H.min(h);
    let crop_w = TILE_W.min(w);
    let mut crop_u8 = vec![0u8; crop_h * crop_w * 3];
    let mut obcrop_u8 = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + x) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop_u8[di + c] = recovered[si + c].round_ties_even().clamp(0.0, 255.0) as u8;
                obcrop_u8[di + c] = observed[si + c].round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let pad_top = TILE_H - crop_h;
    let pad_right = TILE_W - crop_w;
    let (crop_pad, obcrop_pad) = if pad_top > 0 || pad_right > 0 {
        (copy_border_reflect(&crop_u8, crop_h, crop_w, pad_top, pad_right, TILE_H, TILE_W),
         copy_border_reflect(&obcrop_u8, crop_h, crop_w, pad_top, pad_right, TILE_H, TILE_W))
    } else {
        (crop_u8.clone(), obcrop_u8.clone())
    };
    // surface input: smooth surface correction of crop itself
    let cropf: Vec<f32> = crop_pad.iter().map(|v| *v as f32).collect();
    let surf_corrected = surface::smooth_surface_correction(&cropf, &cropf, TILE_H, TILE_W, variant_right, TILE_H, TILE_W);
    // structural + compression features on rounded crop
    let cropf32: Vec<f32> = crop_pad.iter().map(|v| *v as f32).collect();
    let sf = features::structure_features_tile(&cropf32, TILE_H, TILE_W);
    let nf = features::compression_noise_features_tile(&cropf32, TILE_H, TILE_W);
    let fa = feature_arrays(variant_right);
    // assemble 29 channels: ob(3) x(3) feat(5) struct(11) phase(4) surf(3)
    let mut inp = vec![0f32; IN_CHANNELS * TILE_H * TILE_W];
    let npix = TILE_H * TILE_W;
    for i in 0..npix {
        for c in 0..3 {
            inp[c * npix + i] = obcrop_pad[i * 3 + c] as f32 / 255.0;
            inp[(3 + c) * npix + i] = crop_pad[i * 3 + c] as f32 / 255.0;
        }
        for c in 0..5 {
            inp[(6 + c) * npix + i] = fa.feat[c * npix + i];
        }
        for c in 0..5 {
            inp[(11 + c) * npix + i] = sf.features[c * npix + i];
        }
        for c in 0..6 {
            inp[(16 + c) * npix + i] = nf[c * npix + i];
        }
    }
    let phase = (h % 16) as f32;
    for y in 0..TILE_H {
        let yy = y as f32;
        for x in 0..TILE_W {
            let i = y * TILE_W + x;
            inp[22 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 8.0).sin();
            inp[23 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 8.0).cos();
            inp[24 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 16.0).sin();
            inp[25 * npix + i] = (2.0 * std::f32::consts::PI * (yy + phase) / 16.0).cos();
        }
    }
    for i in 0..npix {
        for c in 0..3 {
            let sv = surf_corrected[i * 3 + c].round_ties_even().clamp(0.0, 255.0);
            inp[(26 + c) * npix + i] = sv / 255.0;
        }
    }
    // run onnx
    use tract_onnx::prelude::*;
    let input = tract_ndarray::Array4::from_shape_vec((1, IN_CHANNELS, TILE_H, TILE_W), inp.clone()).unwrap();
    let model = models.get(variant_right);
    let result = model.run(tvec!(input.into_tensor().into())).unwrap();
    let out_arr = result[0].to_array_view::<f32>().unwrap();
    // insert prediction into recovered copy
    let mut inserted = recovered.to_vec();
    let sh = crop_h;
    let sw = crop_w;
    for y in 0..sh {
        for x in 0..sw {
            let py = pad_top + y;
            let di = ((h - sh + y) * w + x) * 3;
            for c in 0..3 {
                inserted[di + c] = out_arr[[0, c, py, x]] * 255.0;
            }
        }
    }
    // surface correction on the whole crop
    let corrected = surface::smooth_surface_correction(recovered, &inserted, h, w, variant_right, TILE_H, TILE_W);
    // attenuation gates
    if variant_right {
        // compression-aware: p80 of channel 16 (residue_ratio constant channel)
        let comp_channel = &inp[16 * npix..17 * npix];
        let mut vals: Vec<f32> = comp_channel.to_vec();
        let p80 = num::percentile(&mut vals, 80.0);
        let wg = ((p80 - 0.15) / 0.15).clamp(0.0, 1.0);
        if wg <= 0.0 {
            return recovered.to_vec();
        }
        if wg >= 1.0 {
            return corrected;
        }
        return recovered.iter().zip(corrected.iter()).map(|(r, c)| r * (1.0 - wg) + c * wg).collect();
    }
    if noise_ratio >= 1.6 {
        return corrected;
    }
    let wg = ((noise_ratio - 0.8) / 0.8).clamp(0.0, 1.0);
    if wg <= 0.0 {
        return recovered.to_vec();
    }
    recovered.iter().zip(corrected.iter()).map(|(r, c)| r * (1.0 - wg) + c * wg).collect()
}

// left pipeline: returns final u8 image
pub fn remove_watermark_left(models: &mut OnnxModels, arr: &[u8], h: usize, w: usize) -> Vec<u8> {
    let mut crop_h = 256.min(h);
    let crop_w = 512.min(w);
    crop_h += (h - crop_h) % 16;
    // extract crop
    let mut crop = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + x) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop[di + c] = arr[si + c];
            }
        }
    }
    let obs_crop: Vec<f32> = crop.iter().map(|v| *v as f32).collect();
    let rec_crop = inverse_alpha_adaptive(&crop, crop_h, crop_w);
    let restored = correct_with_student(models, &obs_crop, &rec_crop, crop_h, crop_w, false);
    // paste back
    let copy_h = 128.min(crop_h);
    let copy_w = 320.min(crop_w);
    let mut final_arr = arr.to_vec();
    for y in 0..crop_h {
        for x in 0..crop_w {
            let use_restored = y >= crop_h - copy_h && x < copy_w;
            let di = ((h - crop_h + y) * w + x) * 3;
            let ci = (y * crop_w + x) * 3;
            for c in 0..3 {
                let v = if use_restored { restored[ci + c] } else { rec_crop[ci + c] };
                final_arr[di + c] = v.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    final_arr
}

// right pipeline
pub fn remove_watermark_right(models: &mut OnnxModels, arr: &[u8], h: usize, w: usize, dx: i32, scale: f32) -> Vec<u8> {
    let copy_h = 128.min(h);
    let copy_w = 320.min(w);
    let mut crop_h = 256.min(h);
    let crop_w = 512.min(w);
    crop_h += (h - crop_h) % 16;
    // crop bottom-right
    let mut crop = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + (w - crop_w + x)) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop[di + c] = arr[si + c];
            }
        }
    }
    let obs_crop: Vec<f32> = crop.iter().map(|v| *v as f32).collect();
    let rec_crop = inverse_alpha_right(&crop, crop_h, crop_w, dx, scale);
    // flip horizontally
    let flip = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0f32; crop_h * crop_w * 3];
        for y in 0..crop_h {
            for x in 0..crop_w {
                let si = (y * crop_w + x) * 3;
                let di = (y * crop_w + (crop_w - 1 - x)) * 3;
                for c in 0..3 {
                    out[di + c] = src[si + c];
                }
            }
        }
        out
    };
    let obs_flip = flip(&obs_crop);
    let rec_flip = flip(&rec_crop);
    let restored = correct_with_student(models, &obs_flip, &rec_flip, crop_h, crop_w, true);
    // final: rec_flip with restored in bottom-left copy window, then unflip and paste
    let mut final_flip = rec_flip.clone();
    for y in (crop_h - copy_h)..crop_h {
        for x in 0..copy_w {
            let i = (y * crop_w + x) * 3;
            for c in 0..3 {
                final_flip[i + c] = restored[i + c];
            }
        }
    }
    let paste = flip(&final_flip);
    let mut cleaned = arr.to_vec();
    for y in 0..crop_h {
        for x in 0..crop_w {
            let di = ((h - crop_h + y) * w + (w - crop_w + x)) * 3;
            let ci = (y * crop_w + x) * 3;
            for c in 0..3 {
                cleaned[di + c] = paste[ci + c].round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    cleaned
}
