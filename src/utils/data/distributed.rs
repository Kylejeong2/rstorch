// Distributed sampler - Splits dataset across multiple processes for distributed training
// Provides DistributedSampler that partitions datasets for data-parallel training across multiple nodes/GPUs
// Connected to: src/utils/data/dataset.rs, src/distributed/distributed.rs
// Used by: Distributed training scripts, multi-process data loading

use super::dataset::Dataset;

/// Sampler that splits dataset indices across multiple processes for
/// data-parallel training (similar to PyTorch `DistributedSampler`).
///
/// It ensures every replica (process) sees a strided subset of
/// the indices but the union still covers the whole (possibly padded)
/// dataset. Padding duplicates the first samples to make the length
/// divisible by `num_replicas`
#[derive(Debug, Clone)]
pub struct DistributedSampler {
    dataset_len: usize,
    num_replicas: usize,
    rank: usize,
    num_samples: usize,
}

impl DistributedSampler {
    /// Create a new sampler.
    ///
    /// * `dataset` – any type that exposes `len()`
    /// * `num_replicas` – world size (total processes)
    /// * `rank` – id of current process (0-based)
    pub fn new(dataset: &Dataset, num_replicas: usize, rank: usize) -> Self {
        assert!(rank < num_replicas, "rank must be in 0..num_replicas");
        let dataset_len = dataset.len();
        let num_samples = dataset_len.div_ceil(num_replicas);

        Self {
            dataset_len,
            num_replicas,
            rank,
            num_samples,
        }
    }

    /// Return the (sub)indices assigned to this replica.
    pub fn indices(&self) -> Vec<usize> {
        (0..self.num_samples)
            .map(|i| (self.rank + i * self.num_replicas) % self.dataset_len)
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.num_samples == 0
    }

    /// Number of samples for this replica (length of `indices()` vector).
    pub fn len(&self) -> usize {
        self.num_samples
    }
}

impl IntoIterator for DistributedSampler {
    type Item = usize;
    type IntoIter = std::vec::IntoIter<usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.indices().into_iter()
    }
}
impl super::Sampler for DistributedSampler {
    fn sample(&self, dataset_len: usize) -> Vec<usize> {
        assert_eq!(dataset_len, self.dataset_len);
        self.indices()
    }
}
