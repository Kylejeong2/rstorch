use rstorch::{
    nn::{
        functional as f, BatchNorm1d, CrossEntropyLoss, Dropout, Flatten, Linear, MSELoss, Module,
        ModuleBase, Parameter, ParameterTensor, ReLU, Sequential,
    },
    Tensor,
};

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (x, y) in actual.iter().zip(expected) {
        assert!(
            (x - y).abs() <= 1e-6 * (1. + y.abs()),
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn sequential_backpropagates_through_batched_linear_and_flatten() {
    let mut layer = Linear::new(2, 1, true);
    layer.weight.set_data(vec![2., -1.]).unwrap();
    layer.bias.as_mut().unwrap().set_data(vec![0.5]).unwrap();
    let mut model = Sequential::new()
        .add(layer)
        .add(ReLU::new())
        .add(Flatten::new());
    let x = Tensor::arange(8).reshape(&[2, 2, 2]).with_grad();
    let y = model.apply(&x).unwrap();
    assert_eq!(y.shape(), [2, 2]);
    close(&y.data(), &[0., 1.5, 3.5, 5.5]);
    y.sum_all().backward();
    close(
        &x.grad().unwrap().data(),
        &[0., 0., 2., -1., 2., -1., 2., -1.],
    );
    let params = model.named_parameters();
    assert_eq!(params[0].0, "0.weight");
    assert_eq!(params[1].0, "0.bias");
    close(&params[0].1.data().grad().unwrap().data(), &[12., 15.]);
    close(&params[1].1.data().grad().unwrap().data(), &[3.]);
    model.zero_grad();
    assert!(model.parameters().iter().all(|p| p.data().grad().is_none()));
    assert!(model.apply(&Tensor::ones(&[4, 3])).is_err());
}

#[test]
fn linear_with_empty_features_reduces_to_bias() {
    let mut linear = Linear::new(0, 2, true);
    let bias = linear.bias.as_mut().unwrap();
    bias.set_data(vec![2., -1.]).unwrap();
    let x = Tensor::zeros(&[2, 0]).unwrap().with_grad();
    let output = linear.apply(&x).unwrap();
    close(&output.data(), &[2., -1., 2., -1.]);
    output.sum_all().backward();
    close(
        &linear.bias.as_ref().unwrap().data().grad().unwrap().data(),
        &[2., 2.],
    );
    assert_eq!(x.grad().unwrap().numel, 0);
}

#[test]
fn inverted_dropout_reuses_its_mask_and_obeys_nested_training_mode() {
    let mut model = Sequential::new().add(Sequential::new().add(Dropout::new(0.5)));
    let x = Tensor::ones(&[64]).with_grad();
    Tensor::manual_seed(42);
    let training = model.apply(&x).unwrap();
    assert!(training.data().contains(&0.) && training.data().contains(&2.));
    Tensor::manual_seed(42);
    assert_eq!(training.data(), model.apply(&x).unwrap().data());
    training.sum_all().backward();
    assert_eq!(training.data(), x.grad().unwrap().data());
    model.eval();
    model.push(Dropout::new(1.));
    assert!(model.apply(&x).unwrap().is_same(&x));
    model.train();
    x.zero_grad();
    model.apply(&x).unwrap().sum_all().backward();
    assert_eq!(x.grad().unwrap().data().as_slice(), [0.; 64]);
}

#[test]
fn pointwise_losses_validate_shapes_and_differentiate_both_inputs() {
    let x = Tensor::of_slice(&[2., -1., 1.]).with_grad();
    let y = Tensor::of_slice(&[0., 2., 1.]).with_grad();
    let loss = f::mse_loss(&x, &y);
    close(&loss.data(), &[13. / 3.]);
    loss.backward();
    close(&x.grad().unwrap().data(), &[4. / 3., -2., 0.]);
    close(&y.grad().unwrap().data(), &[-4. / 3., 2., 0.]);
    x.zero_grad();
    y.zero_grad();
    f::l1_loss(&x, &y).backward();
    close(&x.grad().unwrap().data(), &[1. / 3., -1. / 3., 0.]);
    close(&y.grad().unwrap().data(), &[-1. / 3., 1. / 3., 0.]);

    let broadcast = Tensor::scalar(1.).with_grad();
    f::mse_loss(&x, &broadcast).backward();
    close(&broadcast.grad().unwrap().data(), &[2. / 3.]);
    assert!(MSELoss::new().forward(&[&x, &Tensor::ones(&[2])]).is_err());

    let logits = Tensor::of_slice(&[1000., -1000., 0.]).with_grad();
    let targets = Tensor::of_slice(&[0., 1., 0.]).with_grad();
    let loss = f::binary_cross_entropy_with_logits(&logits, &targets);
    close(&loss.data(), &[(2000. + std::f32::consts::LN_2) / 3.]);
    loss.backward();
    close(
        &logits.grad().unwrap().data(),
        &[1. / 3., -1. / 3., 0.5 / 3.],
    );
    close(
        &targets.grad().unwrap().data(),
        &[-1000. / 3., 1000. / 3., 0.],
    );
}

// Reference values from torch.nn.functional.cross_entropy on CPU (float32).
#[test]
fn spatial_cross_entropy_is_stable_and_skips_ignored_indices() {
    let x = Tensor::from_vec(
        vec![1000., 2., 3., -1000., 2., 5., 1., 1., 0., 1., 1., -1.],
        &[2, 2, 3],
    )
    .unwrap()
    .with_grad();
    let y = Tensor::from_vec(vec![1., 0., -100., 1., 0., 1.], &[2, 3]).unwrap();
    let loss = f::cross_entropy_loss(&x, &y);
    close(&loss.data(), &[400.67853]);
    loss.backward();
    close(
        &x.grad().unwrap().data(),
        &[
            0.2,
            -0.1,
            0.,
            -0.2,
            0.1,
            0.,
            0.1,
            -0.1,
            0.14621173,
            -0.1,
            0.1,
            -0.14621171,
        ],
    );
    x.zero_grad();
    let ignored = f::cross_entropy_loss(&x, &Tensor::full(&[2, 3], -100.));
    assert!(ignored.item().is_nan());
    ignored.backward();
    close(&x.grad().unwrap().data(), &[0.; 12]);
    for invalid in [0.5, -1., 2., f32::NAN] {
        let target = Tensor::full(&[2, 3], invalid);
        assert!(CrossEntropyLoss::new().forward(&[&x, &target]).is_err());
    }
}

#[test]
fn probability_targets_give_gradients_for_logits_and_targets() {
    let x = Tensor::from_vec(vec![3., 0., -1., -1., 0., 1.], &[2, 3])
        .unwrap()
        .with_grad();
    let y = Tensor::from_vec(vec![0.2, 0.3, 0.5, 0.1, 0.7, 0.], &[2, 3])
        .unwrap()
        .with_grad();
    let loss = f::cross_entropy_loss(&x, &y);
    close(&loss.data(), &[2.0959842]);
    loss.backward();
    close(
        &x.grad().unwrap().data(),
        &[
            0.36811978,
            -0.1266937,
            -0.2414261,
            -0.01398777,
            -0.2521086,
            0.2660964,
        ],
    );
    close(
        &y.grad().unwrap().data(),
        &[
            0.032941956,
            1.5329419,
            2.032942,
            1.203803,
            0.70380294,
            0.20380297,
        ],
    );
}

#[test]
fn registration_and_legacy_state_are_deterministic_and_strict() {
    let mut root = ModuleBase::new();
    root.add_module("z".into(), Box::new(Linear::new(1, 1, false)));
    root.add_parameter("extra".into(), Box::new(ParameterTensor::new(&[1])));
    root.add_module("a".into(), Box::new(Linear::new(1, 1, false)));
    assert_eq!(root.modules_mut().len(), 2);
    assert_eq!(root.parameters_mut().len(), 3);
    let keys = root
        .named_parameters()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    assert_eq!(keys, ["extra", "a.weight", "z.weight"]);

    let original = root.state_dict();
    let mut malformed = original.clone();
    malformed.insert("param0".into(), vec![99.]);
    malformed.insert("param2".into(), vec![]);
    assert!(root.load_state_dict(&malformed).is_err());
    assert_eq!(root.state_dict(), original);
    malformed.remove("param2");
    assert!(root.load_state_dict(&malformed).is_err());
}

fn path(extension: &str) -> String {
    std::env::temp_dir()
        .join(format!("rstorch-{}.{extension}", rand::random::<u64>()))
        .to_string_lossy()
        .into_owned()
}

#[test]
fn checkpoints_restore_running_stats_shapes_and_existing_parameter_handles() {
    let build = || {
        Sequential::new()
            .add(Linear::new(2, 3, true))
            .add(BatchNorm1d::new(3))
    };
    let x = Tensor::arange(8).reshape(&[4, 2]);
    let mut model = build();
    model.apply(&x).unwrap();
    model.eval();
    let expected = model.apply(&x).unwrap();

    for extension in ["json", "safetensors"] {
        let file = path(extension);
        model.save(&file).unwrap();
        if extension == "safetensors" {
            let bytes = std::fs::read(&file).unwrap();
            let weights = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            assert_eq!(weights.tensor("0.weight").unwrap().shape(), [3, 2]);
            let counter = weights.tensor("1.num_batches_tracked").unwrap();
            assert_eq!(counter.dtype(), safetensors::Dtype::I64);
            assert_eq!(counter.data(), 1i64.to_le_bytes());
        }
        let mut restored = build();
        restored.eval();
        let handle = restored.parameters()[0].data().clone();
        restored.load(&file).unwrap();
        std::fs::remove_file(file).unwrap();
        assert!(handle.is_same(restored.parameters()[0].data()));
        assert_eq!(model.state_dict(), restored.state_dict());
        assert_eq!(expected.data(), restored.apply(&x).unwrap().data());
    }

    // Equal element counts should not hide a shape mismatch.
    let mut incompatible = Linear::new(3, 2, false);
    let original = incompatible.state_dict();
    let file = path("safetensors");
    Linear::new(2, 3, false).save(&file).unwrap();
    assert!(incompatible.load(&file).is_err());
    assert_eq!(incompatible.state_dict(), original);
    std::fs::remove_file(file).unwrap();
}

#[test]
fn freezing_after_forward_suppresses_pending_updates() {
    use rstorch::{
        nn::{Parameter, ParameterTensor},
        optim::{Optimizer, SGD},
        Tensor,
    };
    let mut p = ParameterTensor::from_tensor(Tensor::scalar(2.));
    let alias = p.data().clone();
    let mut opt = SGD::new(vec![alias.clone()], 0.1, 0.);
    let loss = p.data().square();
    p.set_requires_grad(false);
    loss.backward();
    assert!(alias.grad().is_none() && !alias.square().requires_grad);
    opt.step();
    assert_eq!(p.data().item(), 2.);
    p.set_requires_grad(true);
    alias.square().backward();
    opt.step();
    assert!((p.data().item() - 1.6).abs() < 1e-6);
}

#[test]
fn class_indices_respect_freezing_through_a_shared_handle() {
    let mut labels = Tensor::of_slice(&[0., 1.]).with_grad();
    let alias = labels.clone();
    labels.set_requires_grad(false);
    let logits = Tensor::zeros(&[2, 2]).unwrap().with_grad();
    f::cross_entropy_loss(&logits, &alias).backward();
    close(&logits.grad().unwrap().data(), &[-0.25, 0.25, 0.25, -0.25]);
    assert!(alias.grad().is_none());
}
