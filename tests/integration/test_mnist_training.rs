//! Offline IDX fixture. Run examples/mnist.rs for the full public dataset.
use flate2::{write::GzEncoder, Compression};
use rstorch::{prelude::*, torchvision::datasets::MNIST, utils::data::TensorDataset};
use std::{fs, io::Write};

#[test]
fn read_idx_and_learn_synthetic_patterns() {
    let tmp = std::env::temp_dir().join(format!("rstorch-idx-{}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();
    let images = tmp.join("images.gz");
    let labels = tmp.join("labels");
    let mut pixels = GzEncoder::new(Vec::new(), Compression::fast());
    for n in [2051u32, 40, 28, 28] {
        pixels.write_all(&n.to_be_bytes()).unwrap();
    }
    let mut classes = [2049u32, 40]
        .into_iter()
        .flat_map(u32::to_be_bytes)
        .collect::<Vec<_>>();
    for i in 0..40 {
        let label = i % 10;
        classes.push(label as u8);
        let mut image = [0; 784];
        image[28 * label..28 * (label + 1)].fill(255);
        pixels.write_all(&image).unwrap();
    }
    fs::write(&images, pixels.finish().unwrap()).unwrap();
    fs::write(&labels, &classes).unwrap();
    let data = MNIST::new(&images, &labels, None, None).unwrap();
    assert_eq!(data.len(), 40);
    assert_eq!(data.get_item(13).unwrap().1, 3);
    assert!(data.get_item(40).is_none());
    let (x, y) = data.tensors().unwrap();
    assert_eq!(x.shape(), &[40, 1, 28, 28]);
    assert_eq!(x.data()[0], 1.);
    assert_eq!(x.data()[28], 0.);
    classes.pop();
    fs::write(&labels, classes).unwrap();
    assert!(MNIST::new(&images, &labels, None, None).is_err());
    fs::remove_dir_all(tmp).unwrap();

    manual_seed(9);
    let ds = TensorDataset::new(&[&x, &y]).unwrap();
    let model = nn::Sequential::new()
        .add(nn::Flatten::new())
        .add(nn::Linear::new(784, 10, true));
    let mut opt = optim::SGD::new(model.parameters(), 0.2, 0.);
    for epoch in 0..4 {
        for batch in ds.batches(16, Some(epoch), false) {
            opt.zero_grad();
            let logits = model.apply(&batch[0]).unwrap();
            nn::functional::cross_entropy_loss(&logits, &batch[1]).backward();
            opt.step();
        }
    }
    let classes = no_grad(|| model.apply(&x)).unwrap().argmax(-1);
    assert_eq!(classes, (0..40).map(|i| i % 10).collect::<Vec<_>>());
}

#[test]
fn seeded_batches_preserve_alignment() {
    let x = Tensor::arange(10);
    let y = &x * 2.;
    let ds = TensorDataset::new(&[&x, &y]).unwrap();
    assert_eq!(ds.batches(4, None, true).len(), 2);
    let batches = || {
        ds.batches(4, Some(10), false)
            .map(|b| {
                assert_eq!((&b[0] * 2.).to_vec(), b[1].to_vec());
                b[0].to_vec()
            })
            .collect::<Vec<_>>()
    };
    let first = batches();
    assert_eq!(first, batches());
    assert_eq!(first[2].len(), 2);
    assert!(TensorDataset::new(&[&x, &Tensor::ones(&[9])]).is_err());
}
