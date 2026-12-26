mod template;
mod imgio;
mod num;
mod detect;
mod features;
mod surface;
mod pipeline;
mod cv2canny;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "--detect-test" {
        // print detection scores for input images: name leftscore beta rightscore dx scale
        for path in &args[2..] {
            let img = imgio::load(path).expect("load");
            let dl = detect::detect_left(&img.data, img.h, img.w, 0.3);
            let dr = detect::detect_right(&img.data, img.h, img.w);
            let name = std::path::Path::new(path).file_stem().unwrap().to_str().unwrap();
            println!("{}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{}", name, dl.score, dl.beta, dl.watermarked, dr.score, dr.beta, dr.dx, dr.scale);
        }
        return;
    }
    if args.len() >= 3 {
        let input = &args[1];
        let output = &args[2];
        let inp = std::path::Path::new(input);
        if inp.is_dir() {
            process_dir(input, output);
        } else {
            process_one(input, output);
        }
        return;
    }
    eprintln!("usage: jmwr <input.png|input_dir> <output.png|output_dir>");
}

fn process_one(input: &str, output: &str) {
    let img = imgio::load(input).expect("load");
    let mut models = pipeline::load_models();
    let outdata = process_pixels(&mut models, &img.data, img.h, img.w);
    match outdata {
        Some(data) => imgio::save(&imgio::RgbImage { w: img.w, h: img.h, data }, output).expect("save"),
        None => { std::fs::copy(input, output).expect("copy"); },
    }
}

fn process_pixels(models: &mut pipeline::OnnxModels, data: &[u8], h: usize, w: usize) -> Option<Vec<u8>> {
    let dl = detect::detect_left(data, h, w, 0.3);
    if dl.watermarked {
        return Some(pipeline::remove_watermark_left(models, data, h, w));
    }
    let dr = detect::detect_right(data, h, w);
    if dr.watermarked {
        return Some(pipeline::remove_watermark_right(models, data, h, w, dr.dx, dr.scale));
    }
    None
}

fn process_dir(input: &str, output: &str) {
    use rayon::prelude::*;
    let outdir = std::path::Path::new(output);
    std::fs::create_dir_all(outdir).expect("mkdir");
    let mut files: Vec<_> = std::fs::read_dir(input)
        .expect("readdir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()),
                Some(ref ext) if ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "webp"
            )
        })
        .collect();
    files.sort();
    files.par_iter().for_each(|path| {
        let out = outdir.join(path.file_name().unwrap());
        process_one(path.to_str().unwrap(), out.to_str().unwrap());
    });
}
