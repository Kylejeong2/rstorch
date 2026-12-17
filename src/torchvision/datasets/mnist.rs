//! Local IDX and gzip reader for the standard MNIST splits.
use crate::Tensor;
use flate2::read::GzDecoder;
use ndarray::{Array1, Array2, Array3, Axis};
use std::{
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

type ImageTransform = Box<dyn Fn(&Array2<u8>) -> Array2<f32>>;
type Error = Box<dyn std::error::Error>;

pub struct MNIST {
    pub data: Array3<u8>,
    pub labels: Array1<u8>,
    pub transform: Option<ImageTransform>,
    pub target_transform: Option<Box<dyn Fn(u8) -> u8>>,
}

fn read_idx(path: &Path, magic: u32) -> Result<(usize, Vec<u8>), Error> {
    let file = BufReader::new(File::open(path)?);
    let mut reader: Box<dyn Read> = if path.extension().is_some_and(|e| e == "gz") {
        Box::new(GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut integer = || -> io::Result<u32> {
        let mut buf = [0; 4];
        reader.read_exact(&mut buf)?;
        Ok(u32::from_be_bytes(buf))
    };
    if integer()? != magic {
        return Err("invalid IDX magic number".into());
    }
    let n = integer()? as usize;
    let pixels = if magic == 2051 {
        if integer()? != 28 || integer()? != 28 {
            return Err("expected 28 by 28 images".into());
        }
        784
    } else {
        1
    };
    let size = n.checked_mul(pixels).ok_or("IDX size overflow")?;
    let mut bytes = Vec::new();
    reader.take(size as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() != size {
        return Err("IDX payload length disagrees with header".into());
    }
    Ok((n, bytes))
}

impl MNIST {
    pub fn new<P: AsRef<Path>>(
        images: P,
        labels: P,
        transform: Option<ImageTransform>,
        target_transform: Option<Box<dyn Fn(u8) -> u8>>,
    ) -> Result<Self, Error> {
        let (n, images) = read_idx(images.as_ref(), 2051)?;
        let (m, labels) = read_idx(labels.as_ref(), 2049)?;
        if n != m || labels.iter().any(|&v| v > 9) {
            return Err("invalid MNIST labels or lengths".into());
        }
        Ok(Self {
            data: Array3::from_shape_vec((n, 28, 28), images)?,
            labels: Array1::from_vec(labels),
            transform,
            target_transform,
        })
    }

    /// Files live under `root/mnist/mnist-data-rs/`. Enable the optional
    /// `download` feature to fetch missing standard files.
    pub fn splits(root: &str) -> Result<(Self, Self), Error> {
        let files = [
            "train-images-idx3-ubyte.gz",
            "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz",
            "t10k-labels-idx1-ubyte.gz",
        ];
        #[cfg(feature = "download")]
        {
            let urls =
                files.map(|name| format!("https://ossci-datasets.s3.amazonaws.com/mnist/{name}"));
            crate::utils::data::Dataset::download(
                &urls.each_ref().map(String::as_str),
                root,
                "mnist",
                "mnist-data-rs",
            )?;
        }
        Self::splits_with_files(root, files[0], files[1], files[2], files[3])
    }

    pub fn splits_with_files(
        root: &str,
        train_data: &str,
        train_label: &str,
        test_data: &str,
        test_label: &str,
    ) -> Result<(Self, Self), Error> {
        let path = Path::new(root).join("mnist/mnist-data-rs");
        let split = |x: &str, y: &str| Self::new(path.join(x), path.join(y), None, None);
        Ok((
            split(train_data, train_label)?,
            split(test_data, test_label)?,
        ))
    }

    pub fn get_item(&self, i: usize) -> Option<(Array2<f32>, u8)> {
        let label = *self.labels.get(i)?;
        let image = self.data.index_axis(Axis(0), i);
        let x = match &self.transform {
            Some(transform) => transform(&image.to_owned()),
            None => image.mapv(|v| v as f32 / 255.),
        };
        Some((
            x,
            self.target_transform.as_ref().map_or(label, |f| f(label)),
        ))
    }

    /// Return normalized NCHW images and a vector of class indices.
    pub fn tensors(&self) -> Result<(Tensor, Tensor), String> {
        let mut x = Vec::with_capacity(self.data.len());
        let mut y = Vec::with_capacity(self.len());
        if self.transform.is_none() && self.target_transform.is_none() {
            x.extend(self.data.iter().map(|&v| v as f32 / 255.));
            y.extend(self.labels.iter().map(|&v| v as f32));
        } else {
            for i in 0..self.len() {
                let (image, label) = self.get_item(i).ok_or("missing MNIST label")?;
                if image.dim() != (28, 28) {
                    return Err("expected transformed 28 by 28 images".into());
                }
                x.extend(image.iter().copied());
                y.push(label as f32);
            }
        }
        Ok((
            Tensor::from_vec(x, &[self.len(), 1, 28, 28])?,
            Tensor::from_vec(y, &[self.len()])?,
        ))
    }

    pub fn len(&self) -> usize {
        self.data.len_of(Axis(0))
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
