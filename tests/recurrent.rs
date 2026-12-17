//! Fixed float32 PyTorch 2.15 references for batch-first recurrent layers.
use rstorch::nn::{GRUCell, LSTMCell, Module, Parameter, GRU, LSTM};
use rstorch::Tensor;

fn close(t: &Tensor, expected: &[f32]) {
    assert_eq!(t.numel, expected.len());
    for (i, (&a, &b)) in t.data().iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "index {i}: {a} != {b}");
    }
}

fn fixture(layer: &dyn Module) -> (Tensor, Tensor, Tensor) {
    for (i, param) in layer.parameters().iter().enumerate() {
        let n = param.data().numel;
        let values = (0..n)
            .map(|j| (j as f32 - (n - 1) as f32 / 2. + i as f32) / 10.)
            .collect();
        param.data().set_data(values).unwrap();
    }
    let x = Tensor::of_slice(&[1., -1., 0.5, 2., -1., 1.])
        .reshape(&[1, 3, 2])
        .with_grad();
    let h = Tensor::of_slice(&[0.25, -0.5])
        .reshape(&[1, 1, 2])
        .with_grad();
    let upstream = (Tensor::arange(6) + 1.).reshape(x.shape());
    (x, h, upstream)
}

#[test]
fn gru_matches_pytorch_including_distinct_hidden_and_input_bias_gradients() {
    let layer = GRU::new(2, 2);
    let (x, h, g) = fixture(&layer);
    let (y, hn) = layer.sequence(&x, Some(&h)).unwrap();
    close(
        &y,
        &[0.307729, -0.104048, 0.554923, 0.195167, 0.591437, 0.375753],
    );
    assert_eq!(hn.shape(), &[1, 1, 2]);
    close(&hn, &[0.591437, 0.375753]);
    y.backward_with_grad(&g);
    close(
        &x.grad().unwrap(),
        &[1.215077, 1.439883, 0.249631, 0.083502, 0.393373, 0.521438],
    );
    close(&h.grad().unwrap(), &[2.969385, 5.17609]);
    let cell = &layer.layers()[0];
    close(
        &cell.bias_ih.data().grad().unwrap(),
        &[0.386582, 0.397807, -1.099319, -4.365632, 3.4164, 3.131593],
    );
    close(
        &cell.bias_hh.data().grad().unwrap(),
        &[0.386582, 0.397807, -1.099319, -4.365632, 1.425958, 1.631607],
    );

    let mut state = h.squeeze_dim(0);
    for s in x.split(1, 1) {
        state = cell.step(&s.squeeze_dim(1), Some(&state)).unwrap();
    }
    close(&state, &hn.data());
}

#[test]
fn lstm_matches_pytorch_including_hidden_and_cell_state_gradients() {
    let layer = LSTM::new(2, 2);
    let (x, h, g) = fixture(&layer);
    let c = Tensor::of_slice(&[1., 0.25]).reshape(h.shape()).with_grad();
    let (y, (hn, cn)) = layer.sequence(&x, Some((&h, &c))).unwrap();
    close(
        &y,
        &[0.407683, 0.262012, 0.290019, 0.368021, 0.333353, 0.479316],
    );
    close(&hn, &[0.333353, 0.479316]);
    close(&cn, &[0.433004, 0.627284]);
    y.backward_with_grad(&g);
    close(
        &x.grad().unwrap(),
        &[
            -0.08538, 0.287995, -0.93539, -0.658086, -0.395604, -0.015225,
        ],
    );
    close(&h.grad().unwrap(), &[0.287995, 0.661369]);
    close(&c.grad().unwrap(), &[0.887957, 2.390572]);
    let cell = &layer.layers()[0];
    close(
        &cell.bias_ih.data().grad().unwrap(),
        &[
            0.998889, 2.130756, 1.392886, 1.160749, 1.492382, 2.163067, 0.403767, 0.568077,
        ],
    );

    let mut state = (h.squeeze_dim(0), c.squeeze_dim(0));
    for s in x.split(1, 1) {
        state = cell
            .step(&s.squeeze_dim(1), Some((&state.0, &state.1)))
            .unwrap();
    }
    close(&state.0, &hn.data());
    close(&state.1, &cn.data());
}

#[test]
fn stacked_layers_support_stateful_chunking_and_unbatched_input() {
    Tensor::manual_seed(44);
    let mut layer = LSTM::with_layers(3, 4, 2).dropout(0.5);
    layer.eval();
    assert!(layer.modules().iter().all(|m| !m.is_training()));
    let names = layer.named_parameters();
    assert_eq!(names.len(), 8);
    assert_eq!(names[0].0, "weight_ih_l0");
    assert_eq!(names[7].0, "bias_hh_l1");
    let x = Tensor::randn(&[2, 17, 3]).with_grad();
    let (y, (h, c)) = layer.sequence(&x, None).unwrap();
    assert_eq!(y.shape(), &[2, 17, 4]);
    assert_eq!(h.shape(), &[2, 2, 4]);
    let (a, (ah, ac)) = layer.sequence(&x.narrow(1, 0, 8), None).unwrap();
    let (b, (bh, bc)) = layer
        .sequence(&x.narrow(1, 8, 9), Some((&ah, &ac)))
        .unwrap();
    close(&Tensor::cat(&[&a, &b], 1), &y.data());
    close(&bh, &h.data());
    close(&bc, &c.data());
    let row = layer.apply(&x.narrow(0, 0, 1).squeeze_dim(0)).unwrap();
    assert_eq!(row.shape(), &[17, 4]);
    close(&row, &y.narrow(0, 0, 1).data());
    (y.sum_all() + h.sum_all() + c.sum_all()).backward();
    assert!(x.grad().unwrap().data().iter().all(|v| v.is_finite()));
    for (_, p) in names {
        let g = p.data().grad().unwrap();
        assert!(g.data().iter().any(|v| v.abs() > 0.));
    }
}

#[test]
fn rejects_wrong_sequence_lengths_initial_states_and_features() {
    let x = Tensor::ones(&[2, 4, 3]);
    let h = Tensor::ones(&[2, 5]);
    assert!(GRU::new(3, 5).sequence(&x, Some(&h)).is_err());
    assert!(GRUCell::new(3, 5).step(&x, None).is_err());
    assert!(LSTMCell::new(3, 5).step(&h, None).is_err());
    assert!(LSTM::new(3, 5).apply(&Tensor::ones(&[2, 0, 3])).is_err());
}
