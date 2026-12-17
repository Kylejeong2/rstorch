//! Data parallel training on one machine. Each worker owns a [ProcessGroup] handle
//! and separate model tensors. Choose host staging or direct CUDA collectives via NCCL.
mod group;
#[cfg(unix)]
pub use group::LocalRendezvous;
pub(crate) use group::Operation;
pub use group::{run_on_devices, Backend, ProcessGroup};

use crate::Tensor;
use std::env;

/// Legacy single-process entry point. Use a ProcessGroup for distributed work.
pub fn init_process_group_rs(rank: usize, world_size: usize) -> Result<(), String> {
    if (rank, world_size) != (0, 1) {
        return Err(
            "legacy API supports one rank. Use an explicit ProcessGroup for multiple ranks".into(),
        );
    }
    Ok(())
}

fn env_index(names: &[&str], default: usize) -> Result<usize, String> {
    for name in names {
        match env::var(name) {
            Ok(value) => return value.parse().map_err(|_| format!("invalid {name}")),
            Err(env::VarError::NotPresent) => continue,
            Err(_) => return Err(format!("invalid {name}")),
        }
    }
    Ok(default)
}

/// Launcher metadata, independent of any explicit local group.
pub fn get_rank() -> Result<usize, String> {
    env_index(&["OMPI_COMM_WORLD_RANK", "RANK"], 0)
}

pub fn get_world_size() -> Result<usize, String> {
    env_index(&["OMPI_COMM_WORLD_SIZE", "WORLD_SIZE"], 1)
}

pub(crate) fn ensure_single_process() -> Result<(), String> {
    init_process_group_rs(get_rank()?, get_world_size()?)
}

pub fn broadcast_tensor_rs(_tensor: &mut Tensor, src: usize) -> Result<(), String> {
    if src != 0 {
        return Err("invalid source rank for a single process".into());
    }
    ensure_single_process()
}

pub fn allreduce_sum_tensor_rs(_tensor: &mut Tensor) -> Result<(), String> {
    ensure_single_process()
}
