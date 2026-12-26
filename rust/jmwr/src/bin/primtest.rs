use std::fs;
fn load_npy(path: &str) -> (Vec<f32>, usize, usize) {
    let bytes = fs::read(path).unwrap();
    let r = npyz::NpyFile::new(&bytes[..]).unwrap();
    let shape = r.shape().to_vec();
    let (h, w) = if shape.len() == 2 { (shape[0] as usize, shape[1] as usize) } else { (1, shape[0] as usize) };
    let data: Vec<f32> = r.data::<f32>().unwrap().map(|v| v.unwrap()).collect();
    (data, h, w)
}
fn cmp(name: &str, a: &[f32], b: &[f32]) {
    let mut maxdiff = 0f32;
    let mut ndiff = 0usize;
    for i in 0..a.len().min(b.len()) {
        let d = (a[i] - b[i]).abs();
        if d > maxdiff { maxdiff = d; }
        if d > 0.01 { ndiff += 1; }
    }
    println!("{:<14} maxdiff={:.6} n>0.01={}", name, maxdiff, ndiff);
}
#[path = "../num.rs"]
mod num;
#[path = "../cv2canny.rs"]
mod cv2canny;
fn main() {
    let (img, h, w) = load_npy("/tmp/primtest/img.npy");
    let (gxx, _, _) = load_npy("/tmp/primtest/gxx.npy");
    cmp("gxx", &num::gaussian_filter_deriv(&img, h, w, 1.5, 0, 2), &gxx);
    let (gxy, _, _) = load_npy("/tmp/primtest/gxy.npy");
    cmp("gxy", &num::gaussian_filter_deriv(&img, h, w, 1.5, 1, 1), &gxy);
    let (gyy, _, _) = load_npy("/tmp/primtest/gyy.npy");
    cmp("gyy", &num::gaussian_filter_deriv(&img, h, w, 1.5, 2, 0), &gyy);
    let (g00, _, _) = load_npy("/tmp/primtest/g00.npy");
    cmp("g00nearest", &num::gaussian_filter_deriv(&img, h, w, 1.5, 0, 0), &g00);
    let (sb1, _, _) = load_npy("/tmp/primtest/sobel1.npy");
    cmp("scipysobel1", &num::scipy_sobel(&img, h, w, 1), &sb1);
    let (sg2, _, _) = load_npy("/tmp/primtest/sgauss2.npy");
    cmp("scipygauss2", &num::gaussian_filter(&img, h, w, 2.0), &sg2);
    let (sm, _, _) = load_npy("/tmp/primtest/smed15.npy");
    cmp("scipymed15", &num::median_filter_nearest(&img, h, w, 15), &sm);
    let (cg05, _, _) = load_npy("/tmp/primtest/cv2g05.npy");
    cmp("cv2gauss05", &num::cv2_gaussian_blur(&img, h, w, 0.5), &cg05);
    let (cg40, _, _) = load_npy("/tmp/primtest/cv2g40.npy");
    cmp("cv2gauss40", &num::cv2_gaussian_blur(&img, h, w, 4.0), &cg40);
    let (csx, _, _) = load_npy("/tmp/primtest/cv2sx.npy");
    cmp("cv2sobelx", &num::cv2_sobel(&img, h, w, 1, 0), &csx);
    let (cm3, _, _) = load_npy("/tmp/primtest/cv2med3.npy");
    cmp("cv2med3", &num::cv2_median_blur3(&img, h, w), &cm3);
    let (cb7, _, _) = load_npy("/tmp/primtest/cv2box7.npy");
    cmp("cv2box7", &num::box_filter(&img, h, w, 7), &cb7);
    let (cd7, _, _) = load_npy("/tmp/primtest/cv2dil7.npy");
    cmp("cv2dilate7", &num::dilate_max(&img, h, w, 7, 1), &cd7);
    let (ca, _, _) = load_npy("/tmp/primtest/cv2area.npy");
    let mya = num::resize_area(&img, h, w, h/2, w/2);
    cmp("cv2area", &mya, &ca);
    let (cin, ch, cw) = load_npy("/tmp/primtest/cv2cubic_in.npy");
    let (cc, _, _) = load_npy("/tmp/primtest/cv2cubic.npy");
    cmp("cv2cubic", &num::resize_cubic_up(&cin, ch, cw, 22, 30), &cc);
    // canny
    let bytes = fs::read("/tmp/primtest/canny_in.npy").unwrap();
    let r = npyz::NpyFile::new(&bytes[..]).unwrap();
    let shape = r.shape().to_vec();
    let (uh, uw) = (shape[0] as usize, shape[1] as usize);
    let u8v: Vec<u8> = r.data::<u8>().unwrap().map(|v| v.unwrap()).collect();
    let eb = fs::read("/tmp/primtest/canny.npy").unwrap();
    let er = npyz::NpyFile::new(&eb[..]).unwrap();
    let edges: Vec<f32> = er.data::<u8>().unwrap().map(|v| v.unwrap() as f32).collect();
    let mycanny = cv2canny::canny_u8(&u8v, uh, uw, 5.0, 15.0);
    let myf: Vec<f32> = mycanny.iter().map(|v| if *v {255.0} else {0.0}).collect();
    cmp("canny", &myf, &edges);
}
