// DataLoader iterator - Converts datasets into mini-batch iterators for training
// Provides DataLoader that creates shuffled mini-batches from datasets with configurable batch size
// Connected to: src/utils/data/dataset.rs, src/utils/data/batch.rs
// Used by: Training loops, model training scripts, examples

use rand::seq::SliceRandom;

use super::batch::Batch;
use super::dataset::Dataset;

/// Trait for sampling indices from a dataset
pub trait Sampler {
    /// Generate indices for the given dataset length
    fn sample(&self, dataset_len: usize) -> Vec<usize>;
}

/// Sequential sampler that returns indices in order
#[derive(Clone, Debug)]
pub struct SequentialSampler;

impl Sampler for SequentialSampler {
    fn sample(&self, dataset_len: usize) -> Vec<usize> {
        (0..dataset_len).collect()
    }
}

/// Random sampler that shuffles indices
#[derive(Clone, Debug)]
pub struct RandomSampler;

impl Sampler for RandomSampler {
    fn sample(&self, dataset_len: usize) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..dataset_len).collect();
        let mut rng = rand::thread_rng();
        indices.shuffle(&mut rng);
        indices
    }
}

/**
Turns a dataset into an iterator of mini-batches ready for training
*/

#[derive(Clone, Debug)]
pub struct DataLoader<'a> {
    dataset: &'a Dataset,
    batch_size: usize,
    indices: Vec<usize>,
    cursor: usize,
}

impl<'a> DataLoader<'a> {
    // <'a> is lifetime param, doesn't cost anything since it is enforced by the compiler
    /// Create a new DataLoader with a sampler.
    pub fn new_with_sampler(
        dataset: &'a Dataset,
        batch_size: usize,
        sampler: Box<dyn Sampler>,
    ) -> Self {
        assert!(batch_size > 0, "batch size must be positive");
        let indices = sampler.sample(dataset.len());
        assert!(
            indices.iter().all(|&i| i < dataset.len()),
            "invalid sampler index"
        );
        Self {
            dataset,
            batch_size,
            indices,
            cursor: 0,
        }
    }

    /// Create a new DataLoader with optional random shuffling.
    pub fn new(dataset: &'a Dataset, batch_size: usize, shuffle: bool) -> Self {
        let sampler: Box<dyn Sampler> = if shuffle {
            Box::new(RandomSampler)
        } else {
            Box::new(SequentialSampler)
        };
        Self::new_with_sampler(dataset, batch_size, sampler)
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Number of batches this loader will produce.
    pub fn len(&self) -> usize {
        self.indices.len().div_ceil(self.batch_size)
    }
}

impl<'a> Iterator for DataLoader<'a> {
    type Item = Batch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.indices.len() {
            return None;
        }
        let end = self
            .cursor
            .saturating_add(self.batch_size)
            .min(self.indices.len());
        let batch_indices = &self.indices[self.cursor..end];
        self.cursor = end;

        let data: Vec<_> = batch_indices
            .iter()
            .map(|&idx| {
                let mut example = self.dataset.examples[idx].clone();
                for field in &self.dataset.fields {
                    if let Some(transform) = &field.transform {
                        transform(&mut example);
                    }
                }
                example
            })
            .collect();
        Some(Batch::new(data))
    }
}
