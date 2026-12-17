//! Mini-batches of aligned tensors. The dataset holds shallow tensor handles.
use crate::Tensor;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

pub struct TensorDataset {
    tensors: Vec<Tensor>,
    len: usize,
}

impl TensorDataset {
    pub fn new(tensors: &[&Tensor]) -> Result<Self, String> {
        let Some(&len) = tensors.first().and_then(|x| x.shape().first()) else {
            return Err("TensorDataset requires at least one non-scalar tensor".into());
        };
        if tensors.iter().any(|t| t.shape().first() != Some(&len)) {
            return Err("TensorDataset tensors must have the same leading dimension".into());
        }
        Ok(Self {
            tensors: tensors.iter().map(|t| (*t).clone()).collect(),
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Each batch has one tensor per column. Supply a different seed each epoch
    /// for reproducible shuffling, or None to preserve the original order.
    pub fn batches(
        &self,
        batch_size: usize,
        shuffle_seed: Option<u64>,
        drop_last: bool,
    ) -> impl ExactSizeIterator<Item = Vec<Tensor>> + '_ {
        assert!(batch_size > 0, "batch size must be positive");
        let order = shuffle_seed.map(|seed| {
            let mut ids: Vec<_> = (0..self.len).collect();
            ids.shuffle(&mut StdRng::seed_from_u64(seed));
            ids
        });
        let count = if drop_last {
            self.len / batch_size
        } else {
            self.len.div_ceil(batch_size)
        };
        (0..count).map(move |i| {
            let start = i * batch_size;
            let end = start.saturating_add(batch_size).min(self.len);
            self.tensors
                .iter()
                .map(|x| match &order {
                    Some(ids) => x.index_select(0, &ids[start..end]),
                    None => x.narrow(0, start, end - start),
                })
                .collect()
        })
    }
}
