// run tract inference on the python-dumped input tensor, compare with python pred
use std::fs;
fn load_npy(path: &str) -> (Vec<f32>, Vec<usize>) {
    let bytes = fs::read(path).unwrap();
    let r = npyz::NpyFile::new(&bytes[..]).unwrap();
    let shape: Vec<usize> = r.shape().iter().map(|v| *v as usize).collect();
    let data: Vec<f32> = r.data::<f32>().unwrap().map(|v| v.unwrap()).collect();
    (data, shape)
}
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
    use tract_onnx::prelude::*;
    let (inp, shape) = load_npy("/tmp/py_inp.npy");
    println!("inp shape {:?}", shape);
    let model = tract_onnx::onnx()
        .model_for_path(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/student_full.onnx"))
        .unwrap()
        .with_input_fact(0, f32::fact([1, 29, 112, 256]).into())
        .unwrap()
        .into_optimized()
        .unwrap()
        .into_runnable()
        .unwrap();
    let input = tract_ndarray::Array4::from_shape_vec((1, 29, 112, 256), inp).unwrap();
    let result = model.run(tvec!(input.into_tensor().into())).unwrap();
    let out = result[0].to_array_view::<f32>().unwrap();
    let flat: Vec<f32> = out.iter().cloned().collect();
    println!("out len {}", flat.len());
    save_npy("/tmp/rs_pred.npy", &flat, &[1, 3, 112, 256]);
}
