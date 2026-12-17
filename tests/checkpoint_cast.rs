use rstorch::{
    nn::{
        checkpoint::{load_cast, save_as, WeightDtype},
        BatchNorm1d, Linear, Module, Parameter,
    },
    Tensor,
};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use std::{fs, path::PathBuf};

fn temp_file() -> PathBuf {
    std::env::temp_dir().join(format!("rstorch-{}.safetensors", rand::random::<u64>()))
}

#[test]
fn half_exports_have_known_little_endian_encodings_and_require_explicit_cast() {
    let values = [1., -2.5, -0., f32::INFINITY, std::f32::consts::PI, 65504.];
    let mut source = Linear::new(3, 2, false);
    source.weight.set_data(values.to_vec()).unwrap();
    for (format, dtype, bits, pi, large) in [
        (
            WeightDtype::F16,
            Dtype::F16,
            [0x3c00u16, 0xc100, 0x8000, 0x7c00, 0x4248, 0x7bff],
            3.140625f32,
            65504.,
        ),
        (
            WeightDtype::BF16,
            Dtype::BF16,
            [0x3f80, 0xc020, 0x8000, 0x7f80, 0x4049, 0x4780],
            3.140625f32,
            65536.,
        ),
    ] {
        let path = temp_file();
        save_as(&source, &path, format).unwrap();
        assert_eq!(source.weight.data().to_vec(), values);
        let bytes = fs::read(&path).unwrap();
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let stored = file.tensor("weight").unwrap();
        assert_eq!(stored.dtype(), dtype);
        assert_eq!(stored.shape(), [2, 3]);
        let wire: Vec<_> = bits.into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(stored.data(), wire);

        let mut model = Linear::new(3, 2, false);
        let handle = model.weight.data().clone();
        let before = handle.to_vec();
        assert!(model.load(path.to_str().unwrap()).is_err());
        assert_eq!(handle.to_vec(), before);
        load_cast(&mut model, &path).unwrap();
        fs::remove_file(path).unwrap();
        assert!(model.weight.data().is_same(&handle));
        assert_eq!(handle.to_vec(), [1., -2.5, -0., f32::INFINITY, pi, large]);
        assert!(handle.data()[2].is_sign_negative());
    }
}

#[test]
fn imported_mixed_precision_weights_support_f32_gradients() {
    let path = temp_file();
    let weights = [0x3c00u16, 0xc000].map(u16::to_le_bytes).concat();
    let bias = 0.5_f32.to_le_bytes();
    let state = [
        (
            "weight",
            TensorView::new(Dtype::F16, vec![1, 2], &weights).unwrap(),
        ),
        ("bias", TensorView::new(Dtype::F32, vec![1], &bias).unwrap()),
    ];
    safetensors::serialize_to_file(state, None, &path).unwrap();

    let mut model = Linear::new(2, 1, true);
    load_cast(&mut model, &path).unwrap();
    let output = model.apply(&Tensor::of_slice(&[5., 2.])).unwrap();
    assert_eq!(output.item(), 1.5);
    output.backward();
    assert_eq!(model.weight.data().grad().unwrap().to_vec(), [5., 2.]);

    save_as(&model, &path, WeightDtype::F32).unwrap();
    let mut other = Linear::new(2, 1, true);
    other.load(path.to_str().unwrap()).unwrap();
    assert_eq!(other.state_dict(), model.state_dict());
    fs::remove_file(path).unwrap();
}

#[test]
fn cast_validates_the_whole_file_before_replacing_weights() {
    let path = temp_file();
    let mut model = Linear::new(2, 1, true);
    let before = model.state_dict();
    for (dtype, shape) in [(Dtype::I16, vec![1, 2]), (Dtype::BF16, vec![2, 1])] {
        let state = [
            (
                "bias",
                TensorView::new(Dtype::F16, vec![1], &[0; 2]).unwrap(),
            ),
            ("weight", TensorView::new(dtype, shape, &[0; 4]).unwrap()),
        ];
        safetensors::serialize_to_file(state, None, &path).unwrap();
        assert!(load_cast(&mut model, &path).is_err());
        assert_eq!(model.state_dict(), before);
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn batch_norm_counter_remains_an_exact_i64() {
    let path = temp_file();
    let source = BatchNorm1d::new(3);
    source.num_batches_tracked.set_data(vec![65537.]).unwrap();
    save_as(&source, &path, WeightDtype::BF16).unwrap();
    let bytes = fs::read(&path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let counter = file.tensor("num_batches_tracked").unwrap();
    assert_eq!(counter.dtype(), Dtype::I64);
    assert_eq!(counter.data(), 65537i64.to_le_bytes());
    assert_eq!(file.tensor("running_mean").unwrap().dtype(), Dtype::BF16);
    let mut model = BatchNorm1d::new(3);
    load_cast(&mut model, &path).unwrap();
    assert_eq!(model.state_dict(), source.state_dict());

    let mut corrupted = file.tensors();
    let (_, entry) = corrupted
        .iter_mut()
        .find(|(name, _)| name == "num_batches_tracked")
        .unwrap();
    *entry = TensorView::new(Dtype::F16, vec![], &[0; 2]).unwrap();
    safetensors::serialize_to_file(corrupted, None, &path).unwrap();
    assert!(load_cast(&mut model, &path).is_err());
    assert_eq!(model.num_batches_tracked.item(), 65537.);
    fs::remove_file(path).unwrap();
}

#[test]
fn tied_leaves_must_agree_in_physical_order_before_any_update() {
    use rstorch::nn::{checkpoint::load_bytes, Sequential};

    let first = Linear::new(2, 2, true);
    let shared = first.weight.data().clone();
    let mut second = Linear::new(2, 2, false);
    *second.weight.data_mut() = shared.clone();
    let mut third = Linear::new(2, 2, false);
    *third.weight.data_mut() = shared.transpose().detach();
    let mut model = Sequential::new().add(first).add(second).add(third);
    let before = model.state_dict();

    let original = [0., 2., 3., 4.];
    let transposed = [0., 3., 2., 4.];
    let checkpoint = |copy: [f32; 4], view: [f32; 4]| {
        let raw = original.map(f32::to_le_bytes).concat();
        let half = copy.map(|x| half::f16::from_f32(x).to_le_bytes()).concat();
        let view = view.map(f32::to_le_bytes).concat();
        let state = [
            (
                "0.bias",
                TensorView::new(Dtype::F32, vec![2], &[0; 8]).unwrap(),
            ),
            (
                "0.weight",
                TensorView::new(Dtype::F32, vec![2, 2], &raw).unwrap(),
            ),
            (
                "1.weight",
                TensorView::new(Dtype::F16, vec![2, 2], &half).unwrap(),
            ),
            (
                "2.weight",
                TensorView::new(Dtype::F32, vec![2, 2], &view).unwrap(),
            ),
        ];
        safetensors::serialize(state, None).unwrap()
    };

    for bytes in [
        checkpoint([-0., 2., 3., 4.], transposed),
        checkpoint(original, original),
    ] {
        let error = load_bytes(&mut model, &bytes, true).unwrap_err();
        assert!(error.to_string().contains("shared storage"));
        assert_eq!(model.state_dict(), before);
    }
    load_bytes(&mut model, &checkpoint(original, transposed), true).unwrap();
    assert_eq!(shared.to_vec(), original);
    assert_eq!(model.parameters()[3].data().to_vec(), transposed);
}
