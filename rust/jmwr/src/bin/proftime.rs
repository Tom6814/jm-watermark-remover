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
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let img = imgio::load(&args[1]).unwrap();
    let t0 = Instant::now();
    let mut models = pipeline::load_models();
    let dl = detect::detect_left(&img.data, img.h, img.w, 0.3);
    let dr = detect::detect_right(&img.data, img.h, img.w);
    println!("detect: {:?} left={} right={}", t0.elapsed(), dl.watermarked, dr.watermarked);
    let t1 = Instant::now();
    if dr.watermarked {
        let _ = pipeline::remove_watermark_right(&mut models, &img.data, img.h, img.w, dr.dx, dr.scale);
    } else {
        let _ = pipeline::remove_watermark_left(&mut models, &img.data, img.h, img.w);
    }
    println!("remove total: {:?}", t1.elapsed());
    // break down: inverse + correct
    let h = img.h; let w = img.w;
    let crop_h = 256.min(h); let crop_w = 512.min(w);
    let crop = &img.data[0..0]; // skip
    let _ = crop;
    let _ = (crop_h, crop_w);
    // time feature extraction alone on a 112x256 tile
    let tile = vec![0f32; 112 * 256 * 3];
    let t2 = Instant::now();
    let _sf = features::structure_features_tile(&tile, 112, 256);
    println!("struct features: {:?}", t2.elapsed());
    let t3 = Instant::now();
    let _nf = features::compression_noise_features_tile(&tile, 112, 256);
    println!("noise features: {:?}", t3.elapsed());
    let t4 = Instant::now();
    let inv: Vec<f32> = (0..112*256*3).map(|v| (v % 255) as f32).collect();
    let rec = inv.clone();
    let _sc = surface::smooth_surface_correction(&inv, &rec, 112, 256, false, 112, 256);
    println!("surface correction: {:?}", t4.elapsed());
}
