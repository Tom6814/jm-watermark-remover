#[path = "../pipeline.rs"]
mod pipeline;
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
fn rss() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap();
    s.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 4096 / 1024 / 1024
}
fn main() {
    println!("rss start {} MB", rss());
    let models = pipeline::load_models();
    println!("rss after both models {} MB", rss());
    drop(models);
    println!("rss after drop {} MB", rss());
}
