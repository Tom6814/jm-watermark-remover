#[path = "../imgio.rs"]
mod imgio;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let img = imgio::load(&args[1]).unwrap();
    imgio::save(&img, "/tmp/rs_decode.png").unwrap();
}
