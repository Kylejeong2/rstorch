use rstorch::{
    nn::{functional::mse_loss, Linear, Module},
    optim::{clip_grad_norm_, Adam, AdamW, Optimizer, OptimizerParams, StepLR, SGD},
    Tensor,
};

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6, "{actual:?} != {expected:?}");
    }
}

#[test]
fn trains_the_original_linear_layer() {
    Tensor::manual_seed(2);
    let model = Linear::new(2, 1, true);
    let mut opt = SGD::new(model.parameters(), 0.2, 0.5);
    let x = Tensor::of_slice(&[-1., -1., -1., 1., 1., -1., 1., 1.]).reshape(&[4, 2]);
    // y = 2x0 - 3x1 + 0.5
    let y = Tensor::of_slice(&[1.5, -4.5, 5.5, -0.5]).reshape(&[4, 1]);
    for _ in 0..64 {
        opt.zero_grad();
        mse_loss(&model.apply(&x).unwrap(), &y).backward();
        opt.step();
    }
    close(&model.apply(&x).unwrap().to_vec(), &y.to_vec());
    close(&model.parameters()[0].data().to_vec(), &[2., -3.]);
    close(&model.parameters()[1].data().to_vec(), &[0.5]);
    opt.zero_grad();
    assert!(model.parameters().iter().all(|p| p.data().grad().is_none()));
}

#[test]
fn tied_weights_are_clipped_and_updated_once() {
    let a = Tensor::scalar(2.).with_grad();
    let b = Tensor::scalar(1.).with_grad();
    let params = vec![a.clone(), b.clone(), a.clone()];
    let mut opt = SGD::new(params.clone(), 0.1, 0.0);
    a.backward_with_grad(&Tensor::scalar(3.));
    b.backward_with_grad(&Tensor::scalar(4.));
    assert_eq!(clip_grad_norm_(params, 2.5), 5.0);
    close(&[opt.clip_grad_norm(10.)], &[2.5]);
    opt.step();
    close(&[a.item(), b.item()], &[1.85, 0.8]);
}

// Expected values computed with torch.optim on CPU (PyTorch 2.15.0).
// The second parameter has no gradient in the middle step. StepLR changes
// the learning rate from 0.05 to 0.01 before the third update.
fn compare_to_torch(build: impl Fn(Vec<Tensor>) -> Box<dyn Optimizer>, expected: &[f32]) {
    let a = Tensor::of_slice(&[1., -2.]).with_grad();
    let b = Tensor::scalar(1.5).with_grad();
    let mut opt = build(vec![a.clone(), b.clone()]);
    let mut scheduler = StepLR::new(2, 0.2);
    for (idx, grad) in [[1., -1.], [0.2, 0.3], [-0.4, 0.1]].iter().enumerate() {
        opt.zero_grad();
        a.backward_with_grad(&Tensor::of_slice(grad));
        if idx != 1 {
            b.backward_with_grad(&Tensor::scalar((idx + 1) as f32));
        }
        opt.step();
        scheduler.step(opt.as_mut());
    }
    close(&[a.data()[0], a.data()[1], b.item()], expected);
}

#[test]
fn matches_torch_sgd_nesterov() {
    compare_to_torch(
        |p| {
            Box::new(
                SGD::new(p, 0.05, 0.9)
                    .with_weight_decay(0.1)
                    .with_nesterov(true),
            )
        },
        &[0.81911385, -1.8385261, 1.3217926],
    );
}

#[test]
fn matches_torch_adam() {
    compare_to_torch(
        |p| {
            Box::new(
                Adam::new(p, 0.05)
                    .with_weight_decay(0.1)
                    .with_betas(0.8, 0.95),
            )
        },
        &[0.9051378, -1.9170793, 1.4405547],
    );
}

#[test]
fn matches_torch_adamw() {
    compare_to_torch(
        |p| {
            Box::new(
                AdamW::new(p, 0.05)
                    .with_weight_decay(0.1)
                    .with_betas(0.8, 0.95),
            )
        },
        &[0.8977495, -1.907292, 1.4317119],
    );
}

fn check_resume(make: impl Fn(Vec<Tensor>, f32) -> Box<dyn Optimizer>) {
    let a = Tensor::of_slice(&[2., 3.]).with_grad();
    let mut opt = make(vec![a.clone()], 0.05);
    a.backward_with_grad(&Tensor::of_slice(&[1., -1.]));
    opt.step();
    let b = Tensor::of_slice(&a.data()).with_grad();
    let mut resumed = make(vec![b.clone()], 0.001);
    let json = serde_json::to_vec(&opt.state_dict()).unwrap();
    resumed
        .load_state_dict(serde_json::from_slice(&json).unwrap())
        .unwrap();
    opt.zero_grad();
    for param in [&a, &b] {
        param.backward_with_grad(&Tensor::of_slice(&[0.2, 0.3]));
    }
    opt.step();
    resumed.step();
    assert_eq!(a.data(), b.data());
    assert_eq!(opt.lr(), resumed.lr());
}

#[test]
fn optimizer_checkpoints_resume_the_same_updates() {
    check_resume(|p, lr| Box::new(SGD::new(p, lr, 0.9)));
    check_resume(|p, lr| Box::new(Adam::new(p, lr)));
    check_resume(|p, lr| Box::new(AdamW::new(p, lr)));
}

#[test]
fn rejects_incompatible_state_before_mutating_optimizer() {
    let params = |name: &str, shape: &[usize]| {
        OptimizerParams::new([(
            "layer".to_owned(),
            name.to_owned(),
            Tensor::ones(shape).with_grad(),
        )])
        .unwrap()
    };
    let mut opt = AdamW::new(params("x", &[2]), 0.01);
    for state in [
        Adam::new(params("x", &[2]), 0.5).state_dict(),
        AdamW::new(params("y", &[2]), 0.5).state_dict(),
        AdamW::new(params("x", &[1, 2]), 0.5).state_dict(),
    ] {
        assert!(opt.load_state_dict(state).is_err());
        assert_eq!(opt.lr(), 0.01);
    }
}

#[test]
fn resumes_scheduler_halfway_through_an_interval() {
    let mut opt = SGD::new(vec![Tensor::ones(&[1])], 0.125, 0.0);
    let mut schedule = StepLR::new(2, 0.5);
    schedule.step(&mut opt);
    assert_eq!(opt.lr(), 0.125);
    let bytes = serde_json::to_vec(&schedule).unwrap();
    let mut resumed: StepLR = serde_json::from_slice(&bytes).unwrap();
    resumed.step(&mut opt);
    assert_eq!(opt.lr(), 0.0625);
}

#[test]
#[should_panic(expected = "optimizers require leaf tensors")]
fn rejects_non_leaf_parameters() {
    let input = Tensor::scalar(1.0).with_grad();
    let _ = Adam::new(vec![input.pow(2.)], 1e-3);
}
