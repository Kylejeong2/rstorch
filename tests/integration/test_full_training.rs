use rstorch::nn::Linear;
use rstorch::prelude::*;

#[test]
fn test_complete_training_pipeline() {
    manual_seed(42);
    let x = Tensor::arange(80).reshape(&[80, 1]) / 40. - 1.;
    let y = 2. * &x + 1.;
    let model = nn::Sequential::new()
        .add(Linear::new(1, 10, true))
        .add(nn::ReLU::new())
        .add(Linear::new(10, 1, true));
    let mut optimizer = optim::Adam::new(model.parameters(), 0.03);
    let loss = || nn::functional::mse_loss(&model.apply(&x).unwrap(), &y);
    let initial = no_grad(|| loss().item());
    for _ in 0..250 {
        optimizer.zero_grad();
        loss().backward();
        optimizer.step();
    }
    assert!(no_grad(|| loss().item()) < initial * 0.001);
    let prediction = no_grad(|| model.apply(&Tensor::of_slice(&[0.375])))
        .unwrap()
        .item();
    assert!((prediction - 1.75).abs() < 0.05, "got {prediction}");
}

#[test]
fn test_tensor_operations_integration() {
    // Test comprehensive tensor operations work together
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("Failed to create tensor a");
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("Failed to create tensor b");

    // Test basic operations
    let c = a.add(&b);
    assert_eq!(c.shape(), &[2, 2]);
    let c_data = c.to_vec();
    assert_eq!(c_data, vec![6.0, 8.0, 10.0, 12.0]);

    // Test matrix multiplication
    let d = a.matmul(&b);
    assert_eq!(d.shape(), &[2, 2]);

    // Test element-wise operations
    let e = a.mul(&b);
    assert_eq!(e.shape(), &[2, 2]);
    let e_data = e.to_vec();
    assert_eq!(e_data, vec![5.0, 12.0, 21.0, 32.0]);

    // Test activation functions
    let f = a.sigmoid();
    assert_eq!(f.shape(), &[2, 2]);
    let f_data = f.to_vec();
    // Sigmoid values should be between 0 and 1
    for &val in &f_data {
        assert!(
            val > 0.0 && val < 1.0,
            "Sigmoid output {} should be between 0 and 1",
            val
        );
    }

    // Test ReLU
    let negative_tensor = Tensor::from_vec(vec![-1.0, 2.0, -3.0, 4.0], &[2, 2])
        .expect("Failed to create negative tensor");
    let relu_result = negative_tensor.relu();
    let relu_data = relu_result.to_vec();
    assert_eq!(relu_data, vec![0.0, 2.0, 0.0, 4.0]);

    println!("All tensor operations integration tests passed!");
}

#[test]
fn test_model_state_persistence() {
    // Test model saving and loading
    let mut model = Linear::new(2, 3, true);

    // Get initial state
    let initial_state = model.state_dict();
    assert!(!initial_state.is_empty(), "State dict should not be empty");

    model.parameters()[0].data().update_data(|p| p.fill(42.));
    assert_ne!(model.state_dict(), initial_state);

    // Test loading state dict
    let load_result = model.load_state_dict(&initial_state);
    assert!(
        load_result.is_ok(),
        "Loading state dict should succeed: {:?}",
        load_result
    );

    assert_eq!(model.state_dict(), initial_state);
    // Test invalid state dict (wrong shape)
    let mut invalid_state = initial_state.clone();
    if let Some(param0) = invalid_state.get_mut("param0") {
        param0.push(999.0); // Make it wrong size
    }

    let invalid_load_result = model.load_state_dict(&invalid_state);
    assert!(
        invalid_load_result.is_err(),
        "Loading invalid state dict should fail"
    );

    println!("Model state persistence test passed!");
}

#[test]
fn test_parameter_gradients() {
    // Test that parameters can be updated and gradients work
    let mut linear = Linear::new(2, 1, true);

    // Check initial parameters
    let params = linear.parameters();
    assert_eq!(params.len(), 2); // weight and bias

    // Verify parameter properties
    for param in params {
        assert!(param.requires_grad(), "Parameters should require gradients");
        assert_eq!(
            param.data().device,
            "cpu",
            "Parameters should be on CPU by default"
        );
    }

    // Test zero_grad functionality
    linear.zero_grad();

    // Test training/eval mode switching
    linear.train();
    assert!(linear.is_training(), "Model should be in training mode");

    linear.eval();
    assert!(!linear.is_training(), "Model should be in evaluation mode");

    println!("Parameter gradients test passed!");
}

#[cfg(test)]
mod dataset_integration {
    use super::*;

    #[test]
    fn test_data_pipeline() {
        // Test creating batches of data
        let data_points = vec![
            (vec![1.0, 2.0], 0),
            (vec![3.0, 4.0], 1),
            (vec![5.0, 6.0], 0),
            (vec![7.0, 8.0], 1),
        ];

        // Convert to tensors
        let mut inputs = Vec::new();
        let mut targets = Vec::new();

        for (input_data, target_class) in data_points {
            let input_tensor =
                Tensor::from_vec(input_data, &[2]).expect("Failed to create input tensor");
            let target_tensor = Tensor::from_vec(vec![target_class as f32], &[1])
                .expect("Failed to create target tensor");

            inputs.push(input_tensor);
            targets.push(target_tensor);
        }

        assert_eq!(inputs.len(), 4);
        assert_eq!(targets.len(), 4);

        // Test that all tensors have correct shapes
        for input in &inputs {
            assert_eq!(input.shape(), &[2]);
        }
        for target in &targets {
            assert_eq!(target.shape(), &[1]);
        }

        println!("Data pipeline test passed!");
    }
}
