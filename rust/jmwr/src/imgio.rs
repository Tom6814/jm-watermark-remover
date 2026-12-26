use anyhow::{Context, Result};
use image::{ImageBuffer, Rgb};

pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    // row-major interleaved rgb uint8
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn get(&self, y: usize, x: usize, c: usize) -> u8 {
        self.data[(y * self.w + x) * 3 + c]
    }
    pub fn set(&mut self, y: usize, x: usize, c: usize, v: u8) {
        self.data[(y * self.w + x) * 3 + c] = v;
    }
}

pub fn load(path: &str) -> Result<RgbImage> {
    let img = image::open(path).with_context(|| format!("open {}", path))?;
    let rgb: ImageBuffer<Rgb<u8>, Vec<u8>> = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok(RgbImage { w, h, data: rgb.into_raw() })
}

pub fn save(img: &RgbImage, path: &str) -> Result<()> {
    let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.w as u32, img.h as u32, img.data.clone())
            .context("buffer")?;
    // PNG compression level: python uses level 4; pixel content is what matters
    buf.save(path).with_context(|| format!("save {}", path))?;
    Ok(())
}
