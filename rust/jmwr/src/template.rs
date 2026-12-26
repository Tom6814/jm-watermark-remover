// Watermark template loading from embedded binary blobs.
// Format: u32le height, u32le width, then h*w f32le alpha, then h*w f32le color.

pub struct Template {
    pub h: usize,
    pub w: usize,
    pub alpha: Vec<f32>,
    pub color: Vec<f32>,
}

fn parse(bin: &[u8]) -> Template {
    let h = u32::from_le_bytes([bin[0], bin[1], bin[2], bin[3]]) as usize;
    let w = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]) as usize;
    let n = h * w;
    let mut alpha = Vec::with_capacity(n);
    let mut color = Vec::with_capacity(n);
    let base = 8;
    for i in 0..n {
        let o = base + i * 4;
        alpha.push(f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]));
    }
    let base2 = base + n * 4;
    for i in 0..n {
        let o = base2 + i * 4;
        color.push(f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]));
    }
    Template { h, w, alpha, color }
}

pub fn left_template() -> Template {
    parse(include_bytes!("../assets/left_template.bin"))
}

pub fn right_template() -> Template {
    parse(include_bytes!("../assets/right_template.bin"))
}
