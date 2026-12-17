use rstorch::{
    inference::{Error, Session, SessionConfig},
    nn::{self, Module, Parameter},
    Device, Tensor,
};
use std::sync::{Arc, Barrier};

fn config() -> SessionConfig {
    SessionConfig::new(&[2], &[1], 4, 1)
}

fn layer(value: f32) -> nn::Linear {
    let layer = nn::Linear::new(2, 1, false);
    layer.weight.data().set_data(vec![value, value]).unwrap();
    layer
}

#[test]
fn frozen_snapshot_validates_before_serving_and_publishing() {
    let network = layer(2.);
    let shared = network.weight.data().clone();
    let session = Session::new(
        nn::Sequential::new()
            .add(network)
            .add(nn::Dropout::new(0.9)),
        config(),
    )
    .unwrap();
    shared.set_data(vec![3., 3.]).unwrap();
    let batch = &[2., 1., 0., 4.];
    assert_eq!(session.predict(batch).unwrap(), [6., 8.]);
    for input in [
        &[][..],
        &[1.],
        &[1., f32::NAN],
        &[0.; 10],
        &[0., f32::INFINITY],
    ] {
        assert_eq!(session.predict(input), Err(Error::InvalidInput));
    }
    assert_eq!(session.reload(layer(f32::NAN)), Err(Error::InvalidOutput));
    assert_eq!(
        session.reload(nn::Linear::new(2, 2, false)),
        Err(Error::InvalidOutput)
    );
    assert_eq!(session.predict(batch).unwrap(), [6., 8.]);
    session.reload(layer(-1.)).unwrap();
    assert_eq!(session.predict(batch).unwrap(), [-3., -4.]);
    assert!(rstorch::is_grad_enabled());
}

#[test]
fn invalid_limits_fail_before_allocation() {
    for cfg in [
        SessionConfig::new(&[usize::MAX, 3], &[1], 1, 1),
        SessionConfig::new(&[2], &[1], 0, 1),
        SessionConfig::new(&[2], &[0], 1, 1),
        SessionConfig::new(&[2], &[1], 1, 0),
    ] {
        assert!(matches!(
            Session::new(layer(1.), cfg),
            Err(Error::InvalidConfig)
        ));
    }
}

struct Controlled(Arc<Barrier>);

impl std::fmt::Display for Controlled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Controlled")
    }
}

impl Module for Controlled {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        assert!(!rstorch::is_grad_enabled());
        let output = inputs[0].sum_dim(1, true);
        match output.item() {
            2. => {
                self.0.wait();
                self.0.wait();
            }
            -1. => panic!("failed forward"),
            _ => {}
        }
        Ok(output)
    }
    fn is_training(&self) -> bool {
        false
    }
    fn set_training(&mut self, _: bool) {}
}

#[test]
fn inflight_request_finishes_on_its_original_snapshot() {
    let barrier = Arc::new(Barrier::new(2));
    let session = Session::new(Controlled(barrier.clone()), config()).unwrap();
    std::thread::scope(|scope| {
        let pending = scope.spawn(|| session.predict(&[1., 1.]));
        barrier.wait();
        let busy = session.predict(&[0., 1.]);
        let reload = session.reload(layer(5.));
        barrier.wait();
        assert_eq!(busy, Err(Error::Busy));
        reload.unwrap();
        assert_eq!(pending.join().unwrap().unwrap(), [2.]);
        assert_eq!(session.predict(&[1., 1.]).unwrap(), [10.]);
    });
}

#[test]
fn panic_retires_only_one_generation_and_releases_capacity() {
    let session = Session::new(Controlled(Arc::new(Barrier::new(1))), config()).unwrap();
    assert_eq!(session.predict(&[-1., 0.]), Err(Error::Unhealthy));
    assert_eq!(session.predict(&[0., 0.]), Err(Error::Unhealthy));
    session.reload(layer(1.)).unwrap();
    assert_eq!(session.predict(&[1., 1.]).unwrap(), [2.]);
}

fn shared_inference(device: Device) {
    let mut cfg = config();
    cfg.device = device;
    cfg.precision = rstorch::amp::Precision::F16;
    cfg.max_in_flight = 8;
    let session = Session::new(
        nn::Sequential::new().add(layer(0.5)).add(nn::ReLU::new()),
        cfg,
    )
    .unwrap();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..20 {
                    assert_eq!(session.predict(&[1., 2., -3., 2.]).unwrap(), [1.5, 0.]);
                }
            });
        }
    });
}

#[test]
fn threaded_cpu_inference() {
    shared_inference(Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn threaded_cuda_inference() {
    shared_inference(Device::Cuda);
    check_embedding_rows(Device::Cuda);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal"]
fn threaded_metal_inference() {
    shared_inference(Device::Metal);
    check_embedding_rows(Device::Metal);
}

#[test]
fn bounded_checkpoint_reload_preserves_last_good_model() {
    let file = std::env::temp_dir().join(format!(
        "rstorch_session_{}.safetensors",
        rand::random::<u128>()
    ));
    nn::checkpoint::save_as(&layer(5.), &file, nn::checkpoint::WeightDtype::F16).unwrap();
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    let mut candidate = layer(3.);
    let session = Session::new(layer(1.), config()).unwrap();
    assert!(nn::checkpoint::load_bytes(&mut candidate, &bytes, false).is_err());
    assert!(nn::checkpoint::load_bytes(&mut candidate, &bytes[..bytes.len() - 1], true).is_err());
    assert_eq!(candidate.weight.data().to_vec(), [3., 3.]);
    assert_eq!(session.predict(&[2., 1.]).unwrap(), [3.]);
    nn::checkpoint::load_bytes(&mut candidate, &bytes, true).unwrap();
    session.reload(candidate).unwrap();
    assert_eq!(session.predict(&[2., 1.]).unwrap(), [15.]);
}

#[test]
fn reload_checks_embedding_rows_even_when_warmup_never_reads_them() {
    check_embedding_rows(Device::Cpu);
}

fn check_embedding_rows(device: Device) {
    use safetensors::{tensor::TensorView, Dtype};
    let model = nn::Embedding::new(2, 1);
    model.weight.data().set_data(vec![2., 3.]).unwrap();
    let mut cfg = SessionConfig::new(&[], &[1], 2, 1);
    cfg.device = device;
    let session = Session::new(model, cfg).unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let data = [4., bad].map(f32::to_le_bytes).concat();
        let view = TensorView::new(Dtype::F32, vec![2, 1], &data).unwrap();
        let bytes = safetensors::serialize([("weight", view)], None).unwrap();
        let mut candidate = nn::Embedding::new(2, 1);
        nn::checkpoint::load_bytes(&mut candidate, &bytes, false).unwrap();
        candidate.to(device).unwrap();
        assert_eq!(session.reload(candidate), Err(Error::InvalidOutput));
        assert_eq!(session.predict(&[0., 1.]).unwrap(), [2., 3.]);
    }
}

#[derive(PartialEq)]
enum Registration {
    Complete,
    MissingParameter,
    MissingBuffer,
    PanicOnEval,
}

struct Custom {
    layer: nn::Linear,
    scale: Tensor,
    registration: Registration,
}

impl std::fmt::Display for Custom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Custom")
    }
}

impl Module for Custom {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        Ok(self.layer.forward(inputs)?.scalar_mul(self.scale.item()))
    }
    fn parameters(&self) -> Vec<&dyn Parameter> {
        self.layer.parameters()
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        if self.registration == Registration::MissingParameter {
            vec![]
        } else {
            self.layer.parameters_mut()
        }
    }
    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        vec![("scale".into(), &self.scale)]
    }
    fn buffers_mut(&mut self) -> Vec<&mut Tensor> {
        if self.registration == Registration::MissingBuffer {
            vec![]
        } else {
            vec![&mut self.scale]
        }
    }
    fn is_training(&self) -> bool {
        self.layer.is_training()
    }
    fn set_training(&mut self, training: bool) {
        assert!(
            self.registration != Registration::PanicOnEval,
            "broken eval"
        );
        self.layer.set_training(training);
    }
}

#[test]
fn incomplete_or_panicking_candidate_never_replaces_frozen_state() {
    let shared = Tensor::scalar(2.);
    let candidate = |registration| Custom {
        layer: layer(1.),
        scale: shared.clone(),
        registration,
    };
    let session = Session::new(candidate(Registration::Complete), config()).unwrap();
    shared.set_data(vec![4.]).unwrap();
    for registration in [Registration::MissingParameter, Registration::MissingBuffer] {
        assert!(matches!(
            session.reload(candidate(registration)),
            Err(Error::Model(_))
        ));
    }
    assert_eq!(
        session.reload(candidate(Registration::PanicOnEval)),
        Err(Error::Unhealthy)
    );
    shared.set_data(vec![f32::NAN]).unwrap();
    assert_eq!(
        session.reload(candidate(Registration::Complete)),
        Err(Error::InvalidOutput)
    );
    assert_eq!(session.predict(&[1., 2.]).unwrap(), [6.]);
}
