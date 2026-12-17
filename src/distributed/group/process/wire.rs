use super::Storage;
use std::{
    io::{self, ErrorKind, Read, Write},
    os::unix::net::{UnixListener, UnixStream},
    path::Path,
    thread,
    time::{Duration, Instant},
};

const TIMEOUT: &str = "process group timed out";
const BLOCK: usize = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) struct Deadline(pub(super) Instant);

impl Deadline {
    pub(super) fn new(timeout: Duration) -> Result<Self, String> {
        if timeout.is_zero() {
            return Err("invalid process group timeout".into());
        }
        Instant::now()
            .checked_add(timeout)
            .map(Self)
            .ok_or_else(|| "invalid process group timeout".into())
    }

    pub(super) fn left(self) -> Result<Duration, String> {
        self.0
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| TIMEOUT.into())
    }

    fn pause(self) -> Result<(), String> {
        thread::sleep(self.left()?.min(Duration::from_millis(2)));
        Ok(())
    }
}

fn error(e: io::Error) -> String {
    match e.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => TIMEOUT.into(),
        ErrorKind::UnexpectedEof | ErrorKind::BrokenPipe | ErrorKind::ConnectionReset => {
            "process group peer disconnected".into()
        }
        _ => format!("process group socket error: {e}"),
    }
}

pub(super) fn connect(
    path: &Path,
    rank: usize,
    world_size: usize,
    adapter: Option<[u8; 16]>,
    deadline: Deadline,
) -> Result<Vec<UnixStream>, String> {
    // Fixed-size header. The final 16 bytes identify a GPU independently of
    // CUDA_VISIBLE_DEVICES, which may assign different ordinals in each process.
    let mut hello = [0; 27];
    hello[..8].copy_from_slice(b"RSTORCH1");
    hello[8] = world_size as u8;
    hello[9] = u8::from(adapter.is_some());
    hello[10] = rank as u8;
    if let Some(uuid) = adapter {
        hello[11..].copy_from_slice(&uuid);
    }
    if rank != 0 {
        let peer = loop {
            deadline.left()?;
            match UnixStream::connect(path) {
                Ok(peer) => break peer,
                Err(e)
                    if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused) =>
                {
                    deadline.pause()?;
                }
                Err(e) => return Err(error(e)),
            }
        };
        peer.send(&hello, deadline)?;
        peer.expect(b'R', deadline)?;
        return Ok(vec![peer]);
    }

    // Never remove a pre-existing socket. Only the rank that bound it removes it.
    let listener = UnixListener::bind(path).map_err(error)?;
    let result = accept(&listener, &hello, world_size, deadline);
    let _ = std::fs::remove_file(path);
    result
}

fn accept(
    listener: &UnixListener,
    hello: &[u8; 27],
    world_size: usize,
    deadline: Deadline,
) -> Result<Vec<UnixStream>, String> {
    listener.set_nonblocking(true).map_err(error)?;
    let mut peers = Vec::with_capacity(world_size - 1);
    let mut seen = [false; 64];
    seen[0] = true;
    let mut devices = vec![hello[11..].to_vec()];
    while peers.len() < world_size - 1 {
        deadline.left()?;
        let peer = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                deadline.pause()?;
                continue;
            }
            Err(e) => return Err(error(e)),
        };
        peer.set_nonblocking(false).map_err(error)?;
        let mut remote = [0; 27];
        peer.receive(&mut remote, deadline)?;
        if remote[..10] != hello[..10] {
            return Err("mismatched protocol, world size or backend".into());
        }
        let rank = usize::from(remote[10]);
        if rank >= world_size || seen[rank] {
            return Err("invalid or duplicate process group rank".into());
        }
        if hello[9] != 0 {
            if devices.iter().any(|uuid| *uuid == remote[11..]) {
                return Err("NCCL ranks must use distinct CUDA devices".into());
            }
            devices.push(remote[11..].to_vec());
        }
        seen[rank] = true;
        peers.push((rank, peer));
    }
    peers.sort_unstable_by_key(|(rank, _)| *rank);
    for (_, peer) in &peers {
        peer.send(b"R", deadline)?;
    }
    Ok(peers.into_iter().map(|(_, peer)| peer).collect())
}

pub(super) trait Peer {
    fn send(&self, bytes: &[u8], deadline: Deadline) -> Result<(), String>;
    fn receive(&self, bytes: &mut [u8], deadline: Deadline) -> Result<(), String>;

    fn number(&self, deadline: Deadline) -> Result<u64, String> {
        let mut bytes = [0; 8];
        self.receive(&mut bytes, deadline)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn expect(&self, marker: u8, deadline: Deadline) -> Result<(), String> {
        let mut byte = [0];
        self.receive(&mut byte, deadline)?;
        if byte[0] != marker {
            return Err("unexpected process group protocol message".into());
        }
        Ok(())
    }

    fn write_values(&self, row: &[Storage], deadline: Deadline) -> Result<(), String> {
        let mut scratch = vec![0u8; BLOCK];
        for tensor in row {
            for chunk in tensor.host().chunks(BLOCK / 4) {
                for (x, bytes) in chunk.iter().zip(scratch.chunks_exact_mut(4)) {
                    bytes.copy_from_slice(&x.to_le_bytes());
                }
                self.send(&scratch[..std::mem::size_of_val(chunk)], deadline)?;
            }
        }
        Ok(())
    }

    fn read_values(
        &self,
        row: &mut [Storage],
        add: bool,
        deadline: Deadline,
    ) -> Result<(), String> {
        let mut scratch = vec![0u8; BLOCK];
        for tensor in row {
            for chunk in tensor.cpu_mut().chunks_mut(BLOCK / 4) {
                self.receive(&mut scratch[..std::mem::size_of_val(chunk)], deadline)?;
                for (x, bytes) in chunk.iter_mut().zip(scratch.chunks_exact(4)) {
                    let y = f32::from_le_bytes(bytes.try_into().unwrap());
                    *x = if add { *x + y } else { y };
                }
            }
        }
        Ok(())
    }
}

fn prepare_io(
    socket: &UnixStream,
    deadline: Deadline,
    set_timeout: fn(&UnixStream, Option<Duration>) -> io::Result<()>,
) -> Result<(), String> {
    match set_timeout(socket, Some(deadline.left()?)) {
        // Darwin rejects setsockopt with EINVAL after the peer closes, even
        // when its final commit is still buffered. Nonblocking I/O can drain
        // those bytes, then report EOF or a broken pipe without hanging.
        Err(e) if cfg!(target_vendor = "apple") && e.kind() == ErrorKind::InvalidInput => {
            socket.set_nonblocking(true).map_err(error)
        }
        result => result.map_err(error),
    }
}

impl Peer for UnixStream {
    // Reapply the remaining time to every partial read/write. A trickling peer
    // cannot reset the full collective timeout with each small message.
    fn send(&self, mut bytes: &[u8], deadline: Deadline) -> Result<(), String> {
        while !bytes.is_empty() {
            prepare_io(self, deadline, UnixStream::set_write_timeout)?;
            match (&*self).write(bytes) {
                Ok(0) => return Err("process group peer disconnected".into()),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(error(e)),
            }
        }
        Ok(())
    }

    fn receive(&self, mut bytes: &mut [u8], deadline: Deadline) -> Result<(), String> {
        while !bytes.is_empty() {
            prepare_io(self, deadline, UnixStream::set_read_timeout)?;
            match (&*self).read(bytes) {
                Ok(0) => return Err("process group peer disconnected".into()),
                Ok(n) => bytes = &mut bytes[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(error(e)),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffered_commit_survives_coordinator_exit() {
        let (root, worker) = UnixStream::pair().unwrap();
        let deadline = Deadline::new(Duration::from_secs(20)).unwrap();
        root.send(b"C", deadline).unwrap();
        drop(root);

        worker.expect(b'C', deadline).unwrap();
        let error = worker.expect(b'C', deadline).unwrap_err();
        assert!(error.contains("disconnected"), "{error}");
        let error = worker.send(b"P", deadline).unwrap_err();
        assert!(error.contains("disconnected"), "{error}");
    }
}
