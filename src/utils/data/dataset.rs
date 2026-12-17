// Dataset container - Main dataset structure with download and splitting functionality
// Provides Dataset struct for managing collections of examples with metadata and utilities
// Connected to: src/utils/data/example.rs, src/utils/data/field.rs, src/utils/functions.rs
// Used by: src/utils/data/dataloader.rs, src/utils/data/distributed.rs, src/torchvision/datasets/

#[cfg(feature = "download")]
use std::fs;
#[cfg(feature = "download")]
use std::path::{Path, PathBuf};

use super::example::Example;
use super::field::Field;
#[cfg(feature = "download")]
use crate::utils::functions::{download_from_url, extract_to_dir};

/// Represents a collection of `Example`s along with field metadata.
///   * holding the data (`examples` and `fields`)
///   * providing helper constructors / length / indexing
///   * exposing a convenience `download` that fetches and extracts archives

#[derive(Clone, Debug)]
pub struct Dataset {
    pub examples: Vec<Example>,
    pub fields: Vec<Field>,
}

impl Dataset {
    /// Create a new dataset from examples & fields metadata.
    pub fn new(examples: Vec<Example>, fields: Vec<Field>) -> Self {
        Self { examples, fields }
    }

    /// Total number of examples.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// Indexing helper (immutable).
    pub fn get(&self, idx: usize) -> Option<&Example> {
        self.examples.get(idx)
    }

    /// Mutable indexing helper.
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut Example> {
        self.examples.get_mut(idx)
    }

    /// Replace an example at `idx`.
    pub fn set(&mut self, idx: usize, value: Example) {
        if let Some(slot) = self.examples.get_mut(idx) {
            *slot = value;
        }
    }

    pub fn splits(
        examples: Vec<Example>,
        fields: Vec<Field>,
        train_ratio: f32,
        valid_ratio: f32,
    ) -> (Dataset, Dataset, Dataset) {
        assert!(train_ratio >= 0. && valid_ratio >= 0. && train_ratio + valid_ratio <= 1.);
        let total = examples.len();
        let train_end = (total as f32 * train_ratio) as usize;
        let valid_end = train_end + (total as f32 * valid_ratio) as usize;

        let mut train = examples;
        let test = train.split_off(valid_end.min(total));
        let valid = train.split_off(train_end.min(train.len()));
        (
            Dataset::new(train, fields.clone()),
            Dataset::new(valid, fields.clone()),
            Dataset::new(test, fields),
        )
    }

    /// Cache complete downloads. A failed download must not poison retries.
    #[cfg(feature = "download")]
    pub fn download(
        urls: &[&str],
        root: &str,
        dirname: &str,
        name: &str,
    ) -> std::io::Result<PathBuf> {
        use std::io::Error;
        let dir = Path::new(root).join(dirname);
        let dest = dir.join(name);
        fs::create_dir_all(&dest)?;
        for url in urls {
            let url = reqwest::Url::parse(url).map_err(Error::other)?;
            let filename = Path::new(url.path())
                .file_name()
                .ok_or_else(|| Error::other("missing filename"))?;
            if dest.join(filename).is_file() {
                continue;
            }
            let archive = dir.join(filename);
            if !archive.is_file() {
                let temp = archive.with_extension("part");
                download_from_url(url.as_str(), &temp, 1 << 20)
                    .map_err(|e| Error::other(e.to_string()))?;
                fs::rename(&temp, &archive)?;
            }
            extract_to_dir(&archive, &dest).map_err(|e| Error::other(e.to_string()))?;
        }
        Ok(dest)
    }
}
