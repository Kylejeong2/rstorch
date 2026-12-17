//! Rank zero coordinates a private, single-machine process group. The control
//! socket carries layout agreement, sample counts and NCCL bootstrap data.
//! Only the host backend sends tensor values over it.
mod wire;
use super::{Backend, Device, Members, Operation, ProcessGroup, Signature, Storage, Tensor};
#[cfg(feature = "nccl")]
use crate::device::nccl;
use std::{
    env,
    ffi::OsStr,
    fs,
    net::Shutdown,
    os::unix::{
        fs::{DirBuilderExt, PermissionsExt},
        net::UnixStream,
    },
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use wire::{Deadline, Peer};

/// Private rendezvous directory for one group. Keep it alive until every
/// worker has connected. Use a fresh instance for each launch.
pub struct LocalRendezvous {
    path: PathBuf,
}

impl LocalRendezvous {
    /// Create a random, owner-only directory for the Unix socket.
    pub fn new() -> Result<Self, String> {
        use rand::{rngs::OsRng, RngCore};
        let mut id = [0u8; 16];
        OsRng.try_fill_bytes(&mut id).map_err(|e| e.to_string())?;
        let name = format!("rstorch-{:032x}", u128::from_ne_bytes(id));
        let mut directory = env::temp_dir().join(&name);
        // macOS has a 104-byte sockaddr_un.sun_path and a long TMPDIR.
        if directory.as_os_str().len() > 100 {
            directory = Path::new("/tmp").join(name);
        }
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&directory)
            .map_err(|e| format!("cannot create rendezvous directory: {e}"))?;
        Ok(Self {
            path: directory.join("s"),
        })
    }

    /// Unix socket path to pass to [ProcessGroup::connect].
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Set the launcher environment for [ProcessGroup::from_env]. Add arguments
    /// as needed and spawn all ranks before waiting for any one of them.
    pub fn command(&self, binary: impl AsRef<OsStr>, rank: usize, world_size: usize) -> Command {
        let mut command = Command::new(binary);
        command
            .env_remove("OMPI_COMM_WORLD_RANK")
            .env_remove("OMPI_COMM_WORLD_SIZE")
            .env("RSTORCH_SOCKET", self.path())
            .env("RANK", rank.to_string())
            .env("LOCAL_RANK", rank.to_string())
            .env("WORLD_SIZE", world_size.to_string());
        command
    }
}

impl Drop for LocalRendezvous {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(self.path.parent().unwrap());
    }
}

impl ProcessGroup {
    /// Join a local group using RSTORCH_SOCKET, RANK and WORLD_SIZE.
    /// Each process selects its own device. All ranks must select the same backend.
    pub fn from_env(device: Device, backend: Backend, timeout: Duration) -> Result<Self, String> {
        let socket = env::var_os("RSTORCH_SOCKET").ok_or("missing RSTORCH_SOCKET")?;
        let index = |key| {
            env::var(key)
                .ok()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("missing or invalid {key}"))
        };
        Self::connect(
            socket,
            index("RANK")?,
            index("WORLD_SIZE")?,
            device,
            backend,
            timeout,
        )
    }

    /// Join 1–64 trusted local processes over a Unix socket in a private
    /// directory. Rank zero binds the socket. Nonzero ranks may start first.
    ///
    /// The timeout applies to rendezvous and each collective. A failed group
    /// cannot be reused. After a process crash, restart all ranks from the same
    /// checkpoint. A crash during final commit can interrupt a subset of ranks.
    pub fn connect(
        path: impl AsRef<Path>,
        rank: usize,
        world_size: usize,
        device: Device,
        backend: Backend,
        timeout: Duration,
    ) -> Result<Self, String> {
        if !(1..=64).contains(&world_size) || rank >= world_size {
            return Err("invalid rank or world size (expected 1–64 workers)".into());
        }
        let path = path.as_ref();
        let dir = path.parent().ok_or("missing socket directory")?;
        let metadata = dir.symlink_metadata().map_err(|e| e.to_string())?;
        if !metadata.is_dir() || metadata.permissions().mode() & 0o077 != 0 {
            return Err("use a private socket directory with mode 0700".into());
        }
        let deadline = Deadline::new(timeout)?;
        let adapter = match backend {
            Backend::Host => {
                device.check()?;
                None
            }
            Backend::Nccl => {
                #[cfg(not(feature = "nccl"))]
                return Err("NCCL requires the nccl feature".into());
                #[cfg(feature = "nccl")]
                if let Device::CudaAt(ordinal) = device {
                    Some(nccl::Transport::adapter_id(ordinal)?)
                } else {
                    return Err("NCCL requires CUDA devices".into());
                }
            }
        };
        let peers = wire::connect(path, rank, world_size, adapter, deadline)?;
        #[cfg(feature = "nccl")]
        let transport = if backend == Backend::Nccl {
            let Device::CudaAt(ordinal) = device else {
                unreachable!()
            };
            let mut id = [0; 128];
            if rank == 0 {
                id = nccl::Transport::unique_id()?;
                for peer in &peers {
                    peer.send(&id, deadline)?;
                }
            } else {
                peers[0].receive(&mut id, deadline)?;
            }
            Some(nccl::Transport::for_rank(
                ordinal,
                rank,
                world_size,
                id,
                deadline.left()?,
            )?)
        } else {
            None
        };
        let connection = Connection {
            rank,
            peers,
            timeout,
            generation: 0,
            failed: None,
        };
        connection.agree(deadline)?;
        Ok(Self {
            rank,
            world_size,
            device: Some(device),
            timeout,
            #[cfg(feature = "nccl")]
            transport,
            members: Members::Processes(connection),
        })
    }
}

pub(super) struct Connection {
    rank: usize,
    // At rank zero these correspond to ranks 1..world_size in numerical order.
    // Every other rank only needs one connection to the coordinator.
    peers: Vec<UnixStream>,
    timeout: Duration,
    generation: u64,
    failed: Option<String>,
}

impl Connection {
    pub(super) fn collect(
        &mut self,
        invalid: Option<&str>,
        signature: &Signature,
        tensors: &[(String, Tensor)],
        samples: usize,
        #[cfg(feature = "nccl")] transport: Option<&nccl::Transport>,
    ) -> Result<(), String> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = if let Some(error) = invalid {
            Err(error.to_owned())
        } else {
            self.exchange(
                signature,
                tensors,
                samples,
                #[cfg(feature = "nccl")]
                transport,
            )
        };
        if let Err(error) = &result {
            self.failed = Some(error.clone());
            for peer in &self.peers {
                let _ = peer.shutdown(Shutdown::Both);
            }
        } else {
            self.generation += 1;
        }
        result
    }

    fn exchange(
        &self,
        signature: &Signature,
        tensors: &[(String, Tensor)],
        samples: usize,
        #[cfg(feature = "nccl")] transport: Option<&nccl::Transport>,
    ) -> Result<(), String> {
        let deadline = Deadline::new(self.timeout)?;
        let total = self.validate(signature, samples, deadline)?;
        let weight = samples as f32 / total as f32;
        let op = signature.op;
        #[cfg(feature = "nccl")]
        let values = if let Some(transport) = transport {
            let collective = match op {
                Operation::Broadcast(src) => nccl::Collective::Broadcast(src),
                Operation::Sum => nccl::Collective::Sum,
                Operation::Mean => nccl::Collective::Mean,
                Operation::WeightedMean => nccl::Collective::Weighted(weight),
            };
            let local = tensors.iter().map(|(_, t)| t.raw_storage()).collect();
            transport.reduce_rank(local, collective, deadline.0)?
        } else {
            self.host(op, tensors, weight, deadline)?
        };
        #[cfg(not(feature = "nccl"))]
        let values = self.host(op, tensors, weight, deadline)?;

        // No rank installs updates until all allocations and transfers succeeded.
        let mut updates = Vec::new();
        if op != Operation::Broadcast(self.rank) && !self.peers.is_empty() {
            for ((_, tensor), value) in tensors.iter().zip(values) {
                updates.push(tensor.prepare_update(value)?);
            }
        }
        self.agree(deadline)?;
        for update in updates {
            update();
        }
        Ok(())
    }

    // Send only locally generated descriptions. Incoming metadata is compared
    // byte for byte and never deserialized into shapes or allocation lengths.
    fn validate(
        &self,
        signature: &Signature,
        samples: usize,
        deadline: Deadline,
    ) -> Result<u64, String> {
        let local = serde_json::to_vec(&(self.generation, signature)).map_err(|e| e.to_string())?;
        if local.len() > 1024 * 1024 {
            return Err("collective metadata exceeds 1 MiB".into());
        }
        let mut total = samples as u64;
        if self.rank == 0 {
            let mut remote = vec![0; local.len()];
            for (index, peer) in self.peers.iter().enumerate() {
                let size = peer.number(deadline)?;
                if size == local.len() as u64 {
                    peer.receive(&mut remote, deadline)?;
                }
                if size != local.len() as u64 || remote != local {
                    return Err(format!(
                        "rank {} collective operation or tensor layout mismatch",
                        index + 1
                    ));
                }
                let count = peer.number(deadline)?;
                if count == 0 {
                    return Err("each rank needs a nonempty batch".into());
                }
                total = total.checked_add(count).ok_or("sample count overflow")?;
            }
            for peer in &self.peers {
                peer.send(&total.to_le_bytes(), deadline)?;
            }
        } else {
            let root = &self.peers[0];
            root.send(&(local.len() as u64).to_le_bytes(), deadline)?;
            root.send(&local, deadline)?;
            root.send(&total.to_le_bytes(), deadline)?;
            total = root.number(deadline)?;
            if total < samples as u64 {
                return Err("invalid collective sample count".into());
            }
        }
        Ok(total)
    }

    fn host(
        &self,
        op: Operation,
        tensors: &[(String, Tensor)],
        weight: f32,
        deadline: Deadline,
    ) -> Result<Vec<Storage>, String> {
        let source = match op {
            Operation::Broadcast(src) => Some(src),
            _ => None,
        };
        let mut values = Vec::with_capacity(tensors.len());
        for (_, tensor) in tensors {
            let mut data = if source.is_some_and(|src| src != self.rank) {
                Storage::from(vec![0.; tensor.numel])
            } else if tensor.is_contiguous() {
                tensor.raw_storage().on(Device::Cpu)?
            } else {
                Storage::Cpu(tensor.data())
            };
            if op == Operation::WeightedMean {
                data.cpu_mut().iter_mut().for_each(|v| *v *= weight);
            }
            values.push(data);
        }
        if self.rank == 0 {
            for (index, peer) in self.peers.iter().enumerate() {
                if source.is_none() || source == Some(index + 1) {
                    peer.read_values(&mut values, source.is_none(), deadline)?;
                }
            }
            if op == Operation::Mean {
                let scale = 1. / (self.peers.len() + 1) as f32;
                for value in &mut values {
                    value.cpu_mut().iter_mut().for_each(|v| *v *= scale);
                }
            }
            for (index, peer) in self.peers.iter().enumerate() {
                if source != Some(index + 1) {
                    peer.write_values(&values, deadline)?;
                }
            }
        } else {
            let root = &self.peers[0];
            if source.is_none() || source == Some(self.rank) {
                root.write_values(&values, deadline)?;
            }
            if source != Some(self.rank) {
                root.read_values(&mut values, false, deadline)?;
            }
        }
        Ok(values)
    }

    fn agree(&self, deadline: Deadline) -> Result<(), String> {
        deadline.left()?;
        if self.rank == 0 {
            for peer in &self.peers {
                peer.expect(b'P', deadline)?;
            }
            for peer in &self.peers {
                peer.send(b"C", deadline)?;
            }
        } else {
            self.peers[0].send(b"P", deadline)?;
            self.peers[0].expect(b'C', deadline)?;
        }
        Ok(())
    }
}
