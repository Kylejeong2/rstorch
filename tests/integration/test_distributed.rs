use rstorch::{
    distributed::ProcessGroup,
    nn::{functional::mse_loss, DistributedDataParallel, Linear, Module, Parameter},
    optim::{Optimizer, SGD},
    Tensor,
};
use std::{thread, time::Duration};

#[test]
fn single_worker_preserves_module_api() {
    let layer = Linear::new(3, 2, true);
    let state = layer.state_dict();
    let mut model = DistributedDataParallel::new(Box::new(layer));
    assert_eq!(model.state_dict(), state);
    assert_eq!(model.named_parameters()[0].0, "weight");
    assert_eq!(
        model.apply(&Tensor::ones(&[2, 3])).unwrap().shape(),
        &[2, 2]
    );
    model.eval();
    assert!(!model.is_training());
    model.train();
    assert!(model.is_training());
    assert!(model.to_string().contains("Linear"));
    model.sync_gradients().unwrap();
}

fn make_layer(weight: f32) -> Linear {
    let layer = Linear::new(1, 1, true);
    layer.weight.data().set_data(vec![weight]).unwrap();
    layer
        .bias
        .as_ref()
        .unwrap()
        .data()
        .set_data(vec![0.])
        .unwrap();
    layer
}

#[test]
fn averaged_gradients_match_a_single_combined_batch() {
    let reference = make_layer(1.);
    let mut opt = SGD::new(reference.parameters(), 0.1, 0.);
    let x = Tensor::of_slice(&[1., 3.]).reshape(&[2, 1]);
    let y = x.scalar_mul(2.);
    mse_loss(&reference.apply(&x).unwrap(), &y).backward();
    opt.step();
    let expected = reference.state_dict();
    assert_eq!(expected["param0"], [2.0]);
    assert_eq!(expected["param1"], [0.4]);

    let ranks = ProcessGroup::local(2, Duration::from_secs(5)).unwrap();
    thread::scope(|scope| {
        for group in ranks {
            let expected = &expected;
            scope.spawn(move || {
                let rank = group.rank() as f32;
                let layer = make_layer(1. + rank);
                let mut model =
                    DistributedDataParallel::with_group(Box::new(layer), group).unwrap();
                assert_eq!(model.parameters()[0].data().item(), 1.);
                let mut opt = SGD::new(model.named_parameters(), 0.1, 0.);
                let x = Tensor::of_slice(&[1. + 2. * rank]);
                let y = x.scalar_mul(2.);
                mse_loss(&model.apply(&x).unwrap(), &y).backward();
                model.sync_gradients().unwrap();
                assert_eq!(model.parameters()[0].data().grad().unwrap().item(), -10.);
                opt.step();
                assert_eq!(&model.state_dict(), expected);
            });
        }
    });
}

#[test]
fn missing_gradient_on_one_worker_is_an_error() {
    let ranks = ProcessGroup::local(2, Duration::from_secs(5)).unwrap();
    thread::scope(|scope| {
        for group in ranks {
            scope.spawn(move || {
                let rank = group.rank();
                let mut model =
                    DistributedDataParallel::with_group(Box::new(make_layer(1.)), group).unwrap();
                if rank == 0 {
                    model.apply(&Tensor::ones(&[1])).unwrap().backward();
                }
                assert!(model.sync_gradients().unwrap_err().contains("mismatch"));
            });
        }
    });
}
