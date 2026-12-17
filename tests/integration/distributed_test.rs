use rstorch::distributed::{allreduce_sum_tensor_rs, broadcast_tensor_rs, init_process_group_rs};
use rstorch::Tensor;

#[test]
fn legacy_api_accepts_only_a_single_process() {
    assert!(init_process_group_rs(0, 0).is_err());
    assert!(init_process_group_rs(0, 2).is_err());
    assert!(init_process_group_rs(1, 1).is_err());
    init_process_group_rs(0, 1).unwrap();
    let mut t = Tensor::of_slice(&[1.0, 2.0]);
    broadcast_tensor_rs(&mut t, 0).unwrap();
    allreduce_sum_tensor_rs(&mut t).unwrap();
    assert_eq!(t.to_vec(), [1., 2.]);
    assert!(broadcast_tensor_rs(&mut t, 1).is_err());
}

use rstorch::distributed::ProcessGroup;
use std::thread;
use std::time::Duration;

#[test]
fn repeated_collectives_on_three_workers() {
    let ranks = ProcessGroup::local(3, Duration::from_secs(5)).unwrap();
    thread::scope(|scope| {
        for mut group in ranks {
            scope.spawn(move || {
                assert_eq!(group.world_size(), 3);
                let rank = group.rank() as f32;
                let value = Tensor::of_slice(&[rank, -rank]);
                group.broadcast(&value, 2).unwrap();
                assert_eq!(value.to_vec(), [2., -2.]);
                for _ in 0..64 {
                    value.set_data(vec![rank, rank + 1.]).unwrap();
                    group.all_reduce_sum(&value).unwrap();
                    assert_eq!(value.to_vec(), [3., 6.]);
                    value.set_data(vec![rank, rank + 1.]).unwrap();
                    group.all_reduce_mean(&value).unwrap();
                    assert_eq!(value.to_vec(), [1., 2.]);
                }
            });
        }
    });
}

#[test]
fn failed_collectives_leave_inputs_unchanged() {
    for mismatch in ["shapes", "operations", "source", "nonleaf"] {
        let ranks = ProcessGroup::local(2, Duration::from_secs(5)).unwrap();
        thread::scope(|scope| {
            for mut group in ranks {
                scope.spawn(move || {
                    let value = match (mismatch, group.rank()) {
                        ("shapes", 1) => Tensor::ones(&[1, 2]),
                        ("nonleaf", 1) => Tensor::ones(&[2]).with_grad().square(),
                        _ => Tensor::ones(&[2]),
                    };
                    let result = match (mismatch, group.rank()) {
                        ("operations", 1) => group.all_reduce_mean(&value),
                        ("source", 1) => group.broadcast(&value, 2),
                        _ => group.all_reduce_sum(&value),
                    };
                    let error = result.unwrap_err();
                    assert!(!error.contains("timed out"));
                    assert_eq!(value.to_vec(), [1., 1.]);
                    assert_eq!(group.all_reduce_sum(&value), Err(error));
                });
            }
        });
    }
}

#[test]
fn missing_rank_times_out_and_invalidates_group() {
    assert!(ProcessGroup::local(0, Duration::from_secs(1)).is_err());
    assert!(ProcessGroup::local(2, Duration::ZERO).is_err());
    let mut ranks = ProcessGroup::local(2, Duration::from_millis(20)).unwrap();
    let x = Tensor::ones(&[1]);
    let error = ranks[0].all_reduce_sum(&x).unwrap_err();
    assert!(error.contains("timed out"));
    assert_eq!(ranks[1].all_reduce_sum(&x), Err(error));
    assert_eq!(x.item(), 1.);
}
