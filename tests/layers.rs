//! Small CPU reference cases. Numerical fixtures use matching PyTorch 2.15
//! float32 layers with the weights and upstream gradients specified below.
use rstorch::nn::{
    scaled_dot_product_attention, AvgPool2d, BatchNorm1d, BatchNorm2d, Conv2d, Conv2dConfig,
    Embedding, LayerNorm, MaxPool2d, Module, MultiheadAttention, Parameter,
};
use rstorch::Tensor;

fn close(t: &Tensor, expected: &[f32]) {
    assert_eq!(t.numel, expected.len());
    for (i, (&a, &b)) in t.data().iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "index {i}: {a} != {b}");
    }
}

fn sequence(shape: &[usize]) -> Tensor {
    (Tensor::arange(shape.iter().product()) + 1.).reshape(shape)
}

#[test]
fn convolution_sums_overlapping_gradients_and_supports_unbatched_inputs() {
    let conv = Conv2d::new(1, 1, 2);
    conv.weight.data().set_data(vec![1.; 4]).unwrap();
    conv.bias
        .as_ref()
        .unwrap()
        .data()
        .set_data(vec![0.])
        .unwrap();
    let x = sequence(&[1, 3, 3]).with_grad();
    let y = conv.apply(&x).unwrap();
    assert_eq!(y.shape(), &[1, 2, 2]);
    close(&y, &[12., 16., 24., 28.]);
    y.sum_all().backward();
    close(&x.grad().unwrap(), &[1., 2., 1., 2., 4., 2., 1., 2., 1.]);
    close(&conv.weight.data().grad().unwrap(), &[12., 16., 24., 28.]);
    assert!(conv.apply(&Tensor::ones(&[2, 4, 4])).is_err());
    assert!(conv.apply(&Tensor::ones(&[1, 1, 1])).is_err());
}

#[test]
fn grouped_convolution_supports_stride_padding_and_dilation() {
    let config = Conv2dConfig {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
        bias: true,
    };
    let conv = Conv2d::with_config(2, 2, 2, config);
    conv.weight
        .data()
        .set_data(vec![1., -1., 2., 3., -1., 1., 1., 2.])
        .unwrap();
    let bias = conv.bias.as_ref().unwrap().data();
    bias.set_data(vec![1., 2.]).unwrap();
    let x = sequence(&[1, 2, 3, 4]).with_grad();
    let y = conv.apply(&x).unwrap();
    assert_eq!(y.shape(), &[1, 2, 2, 2]);
    close(&y, &[19., 37., -5., -1., 38., 60., 20., 4.]);
    y.backward_with_grad(&sequence(y.shape()));
    close(
        &x.grad().unwrap(),
        &[
            0., 0., 0., 0., 0., 8., 0., 2., 0., 0., 0., 0., 0., 0., 0., 0., 0., 15., 0., 20., 0.,
            0., 0., 0.,
        ],
    );
    close(
        &conv.weight.data().grad().unwrap(),
        &[24., 50., 12., 22., 144., 286., 108., 210.],
    );
    close(&bias.grad().unwrap(), &[10., 26.]);
}

#[test]
fn pointwise_convolution_accumulates_across_batches() {
    let conv = Conv2d::with_config(
        2,
        1,
        1,
        Conv2dConfig {
            bias: false,
            ..Default::default()
        },
    );
    conv.weight.data().set_data(vec![1., -2.]).unwrap();
    let x = sequence(&[2, 2, 1, 2]).with_grad();
    let y = conv.apply(&x).unwrap();
    close(&y, &[-5., -6., -9., -10.]);
    y.sum_all().backward();
    close(&conv.weight.data().grad().unwrap(), &[14., 22.]);
    close(&x.grad().unwrap(), &[1., 1., -2., -2., 1., 1., -2., -2.]);
}

#[test]
fn max_pool_resolves_ties_in_scan_order_and_adds_overlaps() {
    let x = Tensor::of_slice(&[9., 0., 0., 0., 9., 0., 0., 0., 0.])
        .reshape(&[1, 1, 3, 3])
        .with_grad();
    let y = MaxPool2d::new(2).stride(1).apply(&x).unwrap();
    close(&y, &[9.; 4]);
    y.sum_all().backward();
    close(&x.grad().unwrap(), &[1., 0., 0., 0., 3., 0., 0., 0., 0.]);
    let y = MaxPool2d::new(2)
        .padding(1)
        .apply(&Tensor::full(&[1, 2, 2], -2.))
        .unwrap();
    close(&y, &[-2.; 4]);
}

#[test]
fn average_pool_can_exclude_padding_from_the_divisor() {
    let x = sequence(&[1, 3, 3]).with_grad();
    let y = AvgPool2d::new(2)
        .stride(1)
        .padding(1)
        .count_include_pad(false)
        .apply(&x)
        .unwrap();
    close(
        &y,
        &[
            1., 1.5, 2.5, 3., 2.5, 3., 4., 4.5, 5.5, 6., 7., 7.5, 7., 7.5, 8.5, 9.,
        ],
    );
    y.sum_all().backward();
    close(
        &x.grad().unwrap(),
        &[2.25, 1.5, 2.25, 1.5, 1., 1.5, 2.25, 1.5, 2.25],
    );
    let y = AvgPool2d::new(2).padding(1).apply(&x).unwrap();
    close(&y, &[0.25, 1.25, 2.75, 7.]);
}

#[test]
fn batch_norm_uses_unbiased_running_variance_and_restores_buffers() {
    let bn = BatchNorm2d::new(2);
    let x = sequence(&[2, 2, 1, 3]).with_grad();
    let y = bn.apply(&x).unwrap();
    close(
        &y,
        &[
            -1.286534, -0.964901, -0.643267, -1.286534, -0.964901, -0.643267, 0.643267, 0.964901,
            1.286534, 0.643267, 0.964901, 1.286534,
        ],
    );
    y.backward_with_grad(
        &Tensor::of_slice(&[1., -1., 0., 2., 0., 1., 2., 0., -3., 1., 0., 1.]).reshape(y.shape()),
    );
    close(
        &x.grad().unwrap(),
        &[
            0.175605, -0.417754, -0.046212, 0.286513, -0.334573, 0.009242, 0.79669, 0.203331,
            -0.711661, 0.097969, -0.201483, 0.142332,
        ],
    );
    close(&bn.weight.data().grad().unwrap(), &[-2.894702, -1.286534]);
    close(&bn.bias.data().grad().unwrap(), &[-1., 5.]);
    close(&bn.running_mean, &[0.5, 0.8]);
    close(&bn.running_var, &[2.06, 2.06]);

    let mut restored = BatchNorm2d::new(2);
    restored.load_state_dict(&bn.state_dict()).unwrap();
    restored.eval();
    let y = restored.apply(&x).unwrap();
    close(
        &y,
        &[
            0.348366, 1.045097, 1.741828, 2.22954, 2.926271, 3.623003, 4.528753, 5.225485,
            5.922216, 6.409928, 7.106659, 7.803391,
        ],
    );
    assert_eq!(restored.num_batches_tracked.item(), 1.);
    let bn = BatchNorm1d::new(2);
    assert!(bn.apply(&Tensor::ones(&[1, 2])).is_err());
    assert!(bn.apply(&Tensor::ones(&[1, 2, 3])).is_ok());
    assert!(bn.apply(&Tensor::ones(&[3, 2])).is_ok());
}

#[test]
fn embedding_accumulates_repeated_tokens_and_ignores_padding_gradients() {
    let table = Embedding::new(3, 2).padding_idx(0);
    close(&table.lookup(&[0]).unwrap(), &[0., 0.]);
    table
        .weight
        .data()
        .set_data(vec![1., 2., 3., 4., 5., 6.])
        .unwrap();
    let ids = Tensor::of_slice(&[1., 2., 0., 1.]).reshape(&[2, 2]);
    let y = table.apply(&ids).unwrap();
    assert_eq!(y.shape(), &[2, 2, 2]);
    close(&y, &[3., 4., 5., 6., 1., 2., 3., 4.]);
    y.backward_with_grad(&sequence(y.shape()));
    close(
        &table.weight.data().grad().unwrap(),
        &[0., 0., 8., 10., 3., 4.],
    );
    for id in [f32::NAN, -1., 0.25, 3.] {
        assert!(table.apply(&Tensor::scalar(id)).is_err());
    }
}

#[test]
fn layer_norm_affine_over_two_dimensions_matches_pytorch() {
    let norm = LayerNorm::with_shape(&[2, 2]);
    norm.weight.data().set_data(vec![1., 0.5, 3., -2.]).unwrap();
    norm.bias.data().set_data(vec![1., 2., 3., 4.]).unwrap();
    let x = Tensor::of_slice(&[1., 2., 2., 4., 3., 5., -2., 1.])
        .reshape(&[2, 2, 2])
        .with_grad();
    let y = norm.apply(&x).unwrap();
    close(
        &y,
        &[
            -0.147074, 1.885293, 2.311756, 0.788193, 1.483368, 2.628378, -1.35031, 4.580041,
        ],
    );
    y.backward_with_grad(&sequence(y.shape()));
    close(
        &x.grad().unwrap(),
        &[
            -4.056981, -0.627864, 6.713408, -2.028561, 1.593757, 2.287636, 4.112698, -7.994091,
        ],
    );
    close(
        &norm.weight.data().grad().unwrap(),
        &[1.269765, 7.081709, -10.83897, 4.103447],
    );
    close(&norm.bias.data().grad().unwrap(), &[6., 8., 10., 12.]);
    assert!(norm.apply(&Tensor::ones(&[4])).is_err());
}

#[test]
fn rectangular_causal_attention_matches_pytorch_values_and_gradients() {
    let q = Tensor::of_slice(&[1., 2., 3., -2., 0., 1.])
        .reshape(&[1, 3, 2])
        .with_grad();
    let k = Tensor::of_slice(&[1., 1., 2., 3.])
        .reshape(&[1, 2, 2])
        .with_grad();
    let v = Tensor::of_slice(&[1., -2., 0., 1., 3., 2.])
        .reshape(&[1, 2, 3])
        .with_grad();
    let y = scaled_dot_product_attention(&q, &k, &v, true).unwrap();
    close(
        &y,
        &[1., -2., 0., 1., -0.348808, 0.660477, 1., 2.022149, 1.608859],
    );
    y.backward_with_grad(&sequence(y.shape()));
    close(
        &q.grad().unwrap(),
        &[0., 0., 5.786747, 11.5735, 6.45214, 12.90428],
    );
    close(
        &k.grad().unwrap(),
        &[-17.36025, 5.121353, 17.36024, -5.121353],
    );
    close(
        &v.grad().unwrap(),
        &[5.048039, 6.91337, 8.778702, 6.951962, 8.08663, 9.221298],
    );
    assert!(scaled_dot_product_attention(&k, &v, &q, false).is_err());
}

#[test]
fn packed_self_attention_and_separate_projections_match_pytorch() {
    let mut mha = MultiheadAttention::new(4, 2).dropout(0.5);
    mha.eval();
    assert!(!mha.out_proj.is_training());
    mha.in_proj_weight
        .data()
        .set_data((-24..24).map(|v| v as f32 / 48.).collect())
        .unwrap();
    mha.out_proj
        .weight
        .data()
        .set_data(Tensor::eye(4).to_vec())
        .unwrap();
    let x = Tensor::of_slice(&[1., 2., 3., 4., 2., -1., 0., 3., 1., -1., 2., 1.])
        .reshape(&[1, 3, 4])
        .with_grad();
    let y = mha.apply(&x).unwrap();
    let expected = [
        1.99367, 2.791138, 1.481577, 1.810816, 1.620146, 2.268204, 1.787804, 2.185093, 1.513532,
        2.118944, 1.861969, 2.27574,
    ];
    close(&y, &expected);
    y.sum_all().backward();
    close(
        &x.grad().unwrap(),
        &[
            1.692011, 1.641619, 1.591226, 1.540833, 0.872299, 1.000276, 1.128253, 1.256229,
            1.087863, 1.269679, 1.451495, 1.633311,
        ],
    );
    close(
        &mha.in_proj_bias.data().grad().unwrap(),
        &[
            -0.987748, -0.329249, 0.44205, 1.326151, 0., 0., 0., 0., 3., 3., 3., 3.,
        ],
    );
    let x = x.reshape(&[3, 4]);
    let query = x.narrow(0, 0, 2);
    let y = mha.forward(&[&query, &x, &x]).unwrap();
    assert_eq!(y.shape(), &[2, 4]);
    close(&y, &expected[..8]);
    assert_eq!(mha.named_parameters()[2].0, "out_proj.weight");
}
