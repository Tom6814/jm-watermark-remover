// dump rust pipeline intermediates for comparison with python
use std::fs;
#[path = "../num.rs"]
mod num;
#[path = "../detect.rs"]
mod detect;
#[path = "../template.rs"]
mod template;
#[path = "../features.rs"]
mod features;
#[path = "../surface.rs"]
mod surface;
#[path = "../cv2canny.rs"]
mod cv2canny;
#[path = "../pipeline.rs"]
mod pipeline;
#[path = "../imgio.rs"]
mod imgio;

fn save_npy(path: &str, data: &[f32], shape: &[usize]) {
    let mut bytes: Vec<u8> = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 0x01, 0x00];
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}{}), }}",
        shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "),
        if shape.len() == 1 { "," } else { "" });
    let mut padded = dict;
    while (10 + padded.len() + 1) % 16 != 0 { padded.push(' '); }
    padded.push('\n');
    bytes.push(padded.len() as u8);
    bytes.push(0);
    bytes.extend_from_slice(padded.as_bytes());
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 && args[2] == "right" {
        dump_right(&args[1]);
        return;
    }
    let img = imgio::load(&args[1]).unwrap();
    let h = img.h;
    let w = img.w;
    let mut crop_h = 256.min(h);
    let crop_w = 512.min(w);
    crop_h += (h - crop_h) % 16;
    println!("crop {}x{}", crop_h, crop_w);
    let mut crop = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + x) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop[di + c] = img.data[si + c];
            }
        }
    }
    // decode check
    let dec: Vec<f32> = crop.iter().map(|v| *v as f32).collect();
    save_npy("/tmp/rs_crop_u8.npy", &dec, &[crop_h, crop_w, 3]);
    let obs_crop: Vec<f32> = crop.iter().map(|v| *v as f32).collect();
    let rec_crop = pipeline::inverse_alpha_adaptive(&crop, crop_h, crop_w);
    save_npy("/tmp/rs_rec_crop.npy", &rec_crop, &[crop_h, crop_w, 3]);
    save_npy("/tmp/rs_obs_crop.npy", &obs_crop, &[crop_h, crop_w, 3]);
    println!("dumped rec/obs crop");
    let (inp, ch, cw, pt, nr) = pipeline::prepare_input(&obs_crop, &rec_crop, crop_h, crop_w, false);
    println!("noise ratio {}", nr);
    save_npy("/tmp/rs_inp.npy", &inp, &[1, 29, 112, 256]);
}

// right variant dump: replicate the right pipeline crop+flip+prepare
pub fn dump_right(path: &str) {
    let img = imgio::load(path).unwrap();
    let h = img.h;
    let w = img.w;
    let dr = detect::detect_right(&img.data, h, w);
    println!("det dx {} scale {} score {}", dr.dx, dr.scale, dr.score);
    let mut crop_h = 256.min(h);
    let crop_w = 512.min(w);
    crop_h += (h - crop_h) % 16;
    let mut crop = vec![0u8; crop_h * crop_w * 3];
    for y in 0..crop_h {
        for x in 0..crop_w {
            let si = ((h - crop_h + y) * w + (w - crop_w + x)) * 3;
            let di = (y * crop_w + x) * 3;
            for c in 0..3 {
                crop[di + c] = img.data[si + c];
            }
        }
    }
    let obs_crop: Vec<f32> = crop.iter().map(|v| *v as f32).collect();
    let rec_crop = pipeline::inverse_alpha_right(&crop, crop_h, crop_w, dr.dx, dr.scale);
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
    save_npy("/tmp/rsr_obs_flip.npy", &obs_flip, &[crop_h, crop_w, 3]);
    save_npy("/tmp/rsr_rec_flip.npy", &rec_flip, &[crop_h, crop_w, 3]);
    let (inp, _, _, _, nr) = pipeline::prepare_input(&obs_flip, &rec_flip, crop_h, crop_w, true);
    println!("noise ratio {}", nr);
    save_npy("/tmp/rsr_inp.npy", &inp, &[1, 29, 112, 256]);
}
