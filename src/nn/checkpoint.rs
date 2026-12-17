//! SafeTensors interop. Weights use little-endian f32. PyTorch's scalar
//! BatchNorm update counter is an i64, represented internally as exact f32.
use super::Module;
use crate::Tensor;
use safetensors::{Dtype, SafeTensors, View};
use std::{borrow::Cow, collections::BTreeMap, io, path::Path};

const MAX_EXACT_COUNTER: i64 = 1 << 24;

struct Weight<'a> {
    tensor: &'a Tensor,
    counter: bool,
}

impl View for Weight<'_> {
    fn dtype(&self) -> Dtype {
        if self.counter {
            Dtype::I64
        } else {
            Dtype::F32
        }
    }

    fn shape(&self) -> &[usize] {
        self.tensor.shape()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        if self.counter {
            (self.tensor.item() as i64).to_le_bytes().to_vec().into()
        } else {
            self.tensor
                .data()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect()
        }
    }

    fn data_len(&self) -> usize {
        if self.counter {
            8
        } else {
            self.tensor.numel * 4
        }
    }
}

fn invalid(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

fn weights(model: &(impl Module + ?Sized)) -> io::Result<BTreeMap<String, Weight<'_>>> {
    let mut weights = BTreeMap::new();
    let parameters = model.named_parameters().into_iter().map(|(name, p)| {
        (
            name,
            Weight {
                tensor: p.data(),
                counter: false,
            },
        )
    });
    let buffers = model.named_buffers().into_iter().map(|(name, tensor)| {
        let counter =
            tensor.shape().is_empty() && name.rsplit('.').next() == Some("num_batches_tracked");
        (name, Weight { tensor, counter })
    });
    for (name, weight) in parameters.chain(buffers) {
        if name == "__metadata__" {
            return Err(invalid("reserved checkpoint tensor name __metadata__"));
        }
        if weights.insert(name, weight).is_some() {
            return Err(invalid("duplicate checkpoint tensor name"));
        }
    }
    Ok(weights)
}

pub(super) fn save(model: &(impl Module + ?Sized), filename: &str) -> io::Result<()> {
    let weights = weights(model)?;
    for weight in weights.values().filter(|weight| weight.counter) {
        let count = weight.tensor.item();
        if !(0.0..=MAX_EXACT_COUNTER as f32).contains(&count) || count.fract() != 0. {
            return Err(invalid("invalid BatchNorm counter"));
        }
    }
    safetensors::serialize_to_file(weights, None, Path::new(filename)).map_err(io::Error::other)
}

pub(super) fn load(model: &(impl Module + ?Sized), bytes: &[u8]) -> io::Result<()> {
    let weights = weights(model)?;
    let file = SafeTensors::deserialize(bytes).map_err(invalid)?;
    if file.len() != weights.len() {
        return Err(invalid(format!(
            "expected {} tensors, found {}",
            weights.len(),
            file.len()
        )));
    }

    // Validate the complete checkpoint before changing the first parameter.
    for (name, weight) in &weights {
        if !weight.tensor.is_leaf() {
            return Err(invalid(format!("cannot load into non-leaf tensor {name}")));
        }
        let stored = file.tensor(name).map_err(invalid)?;
        if stored.shape() != weight.shape() || stored.dtype() != weight.dtype() {
            return Err(invalid(format!(
                "expected {name} to be {:?} {:?}, found {:?} {:?}",
                weight.dtype(),
                weight.shape(),
                stored.dtype(),
                stored.shape()
            )));
        }
        if weight.counter {
            let count = i64::from_le_bytes(stored.data().try_into().map_err(invalid)?);
            if !(0..=MAX_EXACT_COUNTER).contains(&count) {
                return Err(invalid("BatchNorm counter outside exact f32 range"));
            }
        }
    }

    for (name, weight) in weights {
        let data = file.tensor(&name).map_err(invalid)?.data();
        let values = if weight.counter {
            vec![i64::from_le_bytes(data.try_into().map_err(invalid)?) as f32]
        } else {
            data.chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect()
        };
        weight.tensor.set_data(values).map_err(invalid)?;
    }
    Ok(())
}
