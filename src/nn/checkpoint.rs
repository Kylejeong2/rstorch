//! SafeTensors checkpoints. [Module::save] and [Module::load] use f32 with
//! exact shape, dtype and name checks. [save_as] and [load_cast] allow lower
//! precision on disk. Master weights and gradients use f32.
//!
//! PyTorch's scalar BatchNorm update counter is always stored as i64.
use super::Module;
use crate::Tensor;
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, View};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    io,
    path::Path,
};

const MAX_EXACT_COUNTER: i64 = 1 << 24;

/// Floating-point format for weights and buffers in a SafeTensors file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    F32,
    F16,
    BF16,
}

impl WeightDtype {
    fn dtype(self) -> Dtype {
        match self {
            Self::F32 => Dtype::F32,
            Self::F16 => Dtype::F16,
            Self::BF16 => Dtype::BF16,
        }
    }
}

struct Weight<'a> {
    tensor: &'a Tensor,
    dtype: Dtype,
}

impl View for Weight<'_> {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        self.tensor.shape()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        let data = self.tensor.data();
        match self.dtype {
            Dtype::F32 => data.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Dtype::F16 => data
                .iter()
                .flat_map(|&x| f16::from_f32(x).to_le_bytes())
                .collect(),
            Dtype::BF16 => data
                .iter()
                .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
                .collect(),
            Dtype::I64 => (data[0] as i64).to_le_bytes().to_vec().into(),
            _ => unreachable!("invalid checkpoint weight type"),
        }
    }

    fn data_len(&self) -> usize {
        self.tensor.numel * (self.dtype.bitsize() / 8)
    }
}

fn invalid(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

fn weights(
    model: &(impl Module + ?Sized),
    format: WeightDtype,
) -> io::Result<BTreeMap<String, Weight<'_>>> {
    let mut weights = BTreeMap::new();
    let parameters = model.named_parameters().into_iter().map(|(name, p)| {
        (
            name,
            Weight {
                tensor: p.data(),
                dtype: format.dtype(),
            },
        )
    });
    let buffers = model.named_buffers().into_iter().map(|(name, tensor)| {
        let dtype = if tensor.shape().is_empty()
            && name.rsplit('.').next() == Some("num_batches_tracked")
        {
            Dtype::I64
        } else {
            format.dtype()
        };
        (name, Weight { tensor, dtype })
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
    save_as(model, filename, WeightDtype::F32)
}

/// Write SafeTensors using the selected floating-point format, regardless of
/// the file extension. Conversion rounds to nearest with ties to even. Values
/// outside the destination's range can become infinite. The model is unchanged.
pub fn save_as(
    model: &(impl Module + ?Sized),
    path: impl AsRef<Path>,
    dtype: WeightDtype,
) -> io::Result<()> {
    let weights = weights(model, dtype)?;
    for weight in weights.values().filter(|weight| weight.dtype == Dtype::I64) {
        let count = weight.tensor.item();
        if !(0.0..=MAX_EXACT_COUNTER as f32).contains(&count) || count.fract() != 0. {
            return Err(invalid("invalid BatchNorm counter"));
        }
    }
    safetensors::serialize_to_file(weights, None, path.as_ref()).map_err(io::Error::other)
}

/// Read a SafeTensors file containing any mix of F16, BF16 and F32 weights
/// into the model's existing f32 tensors. Names and shapes must match.
/// Integer BatchNorm counters retain the same validation as [Module::load].
pub fn load_cast(model: &mut (impl Module + ?Sized), path: impl AsRef<Path>) -> io::Result<()> {
    load_weights(model, &std::fs::read(path)?, true)
}

/// Load a SafeTensors checkpoint from an already bounded byte slice.
/// Accept half precision weights when `allow_cast` is set. All names, shapes,
/// dtypes and device allocations are checked before updating any parameters.
/// Tensors sharing storage must agree after decoding and undoing permutations.
pub fn load_bytes(
    model: &mut (impl Module + ?Sized),
    bytes: &[u8],
    allow_cast: bool,
) -> io::Result<()> {
    load_weights(model, bytes, allow_cast)
}

pub(super) fn load(model: &(impl Module + ?Sized), bytes: &[u8]) -> io::Result<()> {
    load_weights(model, bytes, false)
}

fn load_weights(model: &(impl Module + ?Sized), bytes: &[u8], allow_cast: bool) -> io::Result<()> {
    let weights = weights(model, WeightDtype::F32)?;
    let file = SafeTensors::deserialize(bytes).map_err(invalid)?;
    if file.len() != weights.len() {
        return Err(invalid(format!(
            "expected {} tensors, found {}",
            weights.len(),
            file.len()
        )));
    }

    // Validate the complete checkpoint before changing the first parameter.
    let mut destinations = HashMap::<usize, (&str, Vec<&str>)>::new();
    for (name, weight) in &weights {
        if !weight.tensor.is_leaf() {
            return Err(invalid(format!("cannot load into non-leaf tensor {name}")));
        }
        let stored = file.tensor(name).map_err(invalid)?;
        let can_cast = allow_cast
            && weight.dtype == Dtype::F32
            && matches!(stored.dtype(), Dtype::F16 | Dtype::BF16);
        if stored.shape() != weight.shape() || (stored.dtype() != weight.dtype && !can_cast) {
            let expected = if allow_cast && weight.dtype == Dtype::F32 {
                "F32, F16 or BF16".to_owned()
            } else {
                format!("{:?}", weight.dtype)
            };
            return Err(invalid(format!(
                "expected {name} to be {expected} {:?}, found {:?} {:?}",
                weight.shape(),
                stored.dtype(),
                stored.shape()
            )));
        }
        if weight.dtype == Dtype::I64 {
            let count = i64::from_le_bytes(stored.data().try_into().map_err(invalid)?);
            if !(0..=MAX_EXACT_COUNTER).contains(&count) {
                return Err(invalid("BatchNorm counter outside exact f32 range"));
            }
        }
        destinations
            .entry(weight.tensor.storage_id())
            .and_modify(|(_, aliases)| aliases.push(name))
            .or_insert((name, Vec::new()));
    }

    let decode = |name: &str| -> io::Result<Vec<f32>> {
        let tensor = file.tensor(name).map_err(invalid)?;
        let data = tensor.data();
        Ok(match tensor.dtype() {
            Dtype::F32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect(),
            Dtype::F16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| f16::from_le_bytes(*bytes).to_f32())
                .collect(),
            Dtype::BF16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| bf16::from_le_bytes(*bytes).to_f32())
                .collect(),
            Dtype::I64 => vec![i64::from_le_bytes(data.try_into().map_err(invalid)?) as f32],
            _ => unreachable!("validated checkpoint dtype"),
        })
    };
    let mut updates = Vec::with_capacity(destinations.len());
    for (name, aliases) in destinations.into_values() {
        let weight = &weights[name];
        let values = decode(name)?;
        if !aliases.is_empty() {
            // Tied leaves may have different logical layouts. Compare the
            // f32 bits each view would write, including signed zero and NaNs.
            let physical = weight.tensor.physical_values(&values);
            for alias in aliases {
                let other = decode(alias)?;
                let other = weights[alias].tensor.physical_values(&other);
                if !physical
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(other.iter().map(|v| v.to_bits()))
                {
                    return Err(invalid(format!(
                        "conflicting values for shared storage: {name} and {alias}"
                    )));
                }
            }
        }
        updates.push(
            weight
                .tensor
                .prepare_update(values.into())
                .map_err(invalid)?,
        );
    }
    for update in updates {
        update();
    }
    Ok(())
}
