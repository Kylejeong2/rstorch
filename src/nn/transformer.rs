//! Dense embeddings, layer normalization and attention. Sequences are batch first.

use super::derivatives::{linearized, norm_grad, Normalization};
use super::{functional::dropout, Linear, Module, Parameter, ParameterTensor};
use crate::Tensor;
use std::fmt;

/// Trainable lookup table. Fractional, non-finite and out-of-range IDs are errors.
pub struct Embedding {
    pub weight: ParameterTensor,
    padding: Option<usize>,
    training: bool,
}

impl Embedding {
    pub fn new(vocabulary: usize, dim: usize) -> Self {
        assert!(vocabulary > 0 && dim > 0);
        Self {
            weight: ParameterTensor::from_tensor(Tensor::randn(&[vocabulary, dim])),
            padding: None,
            training: true,
        }
    }

    /// Zero this row at initialization and exclude it from weight gradients.
    pub fn padding_idx(mut self, idx: usize) -> Self {
        assert!(idx < self.weight.shape()[0]);
        let width = self.weight.shape()[1];
        self.weight
            .data()
            .update_data(|data| data[idx * width..(idx + 1) * width].fill(0.));
        self.padding = Some(idx);
        self
    }

    /// Look up integer IDs directly, avoiding a conversion to floating point.
    pub fn lookup(&self, indices: &[usize]) -> Result<Tensor, String> {
        self.rows(indices.to_vec(), &[indices.len()])
    }

    fn rows(&self, ids: Vec<usize>, shape: &[usize]) -> Result<Tensor, String> {
        let weight = self.weight.data();
        let (vocab, width) = (weight.shape()[0], weight.shape()[1]);
        let mut out_shape = shape.to_vec();
        out_shape.push(width);
        let mut out = Vec::with_capacity(ids.len() * width);
        let table = weight.data();
        for &id in &ids {
            if id >= vocab {
                return Err(format!(
                    "embedding index {id} out of range for {vocab} rows"
                ));
            }
            out.extend_from_slice(&table[id * width..(id + 1) * width]);
        }
        let precision = crate::amp::current_precision();
        if precision != crate::amp::Precision::F32 {
            out = precision.round(&out);
        }
        let padding = self.padding;
        let ids = std::sync::Arc::new(ids);
        let lookup = ids.clone();
        Ok(linearized(
            out,
            &out_shape,
            weight,
            move |values| {
                let mut rows = vec![0.; lookup.len() * width];
                for (&id, row) in lookup.iter().zip(rows.chunks_exact_mut(width)) {
                    if Some(id) != padding {
                        row.copy_from_slice(&values[id * width..(id + 1) * width]);
                    }
                }
                rows
            },
            move |grad| {
                let mut dw = vec![0.; vocab * width];
                for (&id, row) in ids.iter().zip(grad.chunks_exact(width)) {
                    if Some(id) != padding {
                        for (d, &g) in dw[id * width..(id + 1) * width].iter_mut().zip(row) {
                            *d += g;
                        }
                    }
                }
                dw
            },
        ))
    }
}

impl Module for Embedding {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = *inputs else {
            return Err("Embedding expects one tensor of token IDs".into());
        };
        let ids = x
            .data()
            .iter()
            .map(|&id| {
                if id >= 0. && id.fract() == 0. {
                    Ok(id as usize)
                } else {
                    Err("embedding indices must be nonnegative integers")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.rows(ids, x.shape())
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        vec![&self.weight]
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        vec![&mut self.weight]
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        vec![("weight".into(), &self.weight)]
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl fmt::Display for Embedding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Embedding({}, {})",
            self.weight.shape()[0],
            self.weight.shape()[1]
        )
    }
}

/// Normalize trailing dimensions independently for each sample, then apply
/// a learned elementwise scale and bias.
pub struct LayerNorm {
    pub weight: ParameterTensor,
    pub bias: ParameterTensor,
    eps: f32,
    training: bool,
}

impl LayerNorm {
    pub fn new(features: usize) -> Self {
        Self::with_shape(&[features])
    }

    pub fn with_shape(normalized_shape: &[usize]) -> Self {
        assert!(!normalized_shape.is_empty() && !normalized_shape.contains(&0));
        Self {
            weight: ParameterTensor::from_tensor(Tensor::ones(normalized_shape)),
            bias: ParameterTensor::from_tensor(Tensor::full(normalized_shape, 0.)),
            eps: 1e-5,
            training: true,
        }
    }

    pub fn eps(mut self, eps: f32) -> Self {
        assert!(eps.is_finite() && eps > 0.);
        self.eps = eps;
        self
    }
}

impl Module for LayerNorm {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let [x] = *inputs else {
            return Err("LayerNorm expects one input".into());
        };
        if !x.shape().ends_with(self.weight.shape()) {
            return Err(format!(
                "LayerNorm expected trailing shape {:?}",
                self.weight.shape()
            ));
        }
        let (weight, bias) = (self.weight.data(), self.bias.data());
        let width = weight.numel;
        let (input, w, b) = (x.data(), weight.data(), bias.data());
        let mut out = Vec::with_capacity(x.numel);
        let save_stats = crate::is_grad_enabled()
            && (x.requires_grad() || weight.requires_grad() || bias.requires_grad());
        let mut stats = Vec::with_capacity(if save_stats { x.numel / width } else { 0 });
        let count = width as f64;
        for row in input.chunks_exact(width) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / count;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / count;
            let inv = (var + self.eps as f64).sqrt().recip();
            if save_stats {
                stats.push((mean, inv));
            }
            for (j, &v) in row.iter().enumerate() {
                out.push(((v as f64 - mean) * inv) as f32 * w[j] + b[j]);
            }
        }
        let need_dx = x.requires_grad();
        let eps = self.eps;
        Ok(Tensor::from_op_with_vjp(
            out,
            x.shape(),
            &[x, weight, bias],
            move |grad| {
                // Save only two scalars per row in addition to input and weight snapshots.
                let mut dx = if need_dx {
                    Vec::with_capacity(grad.len())
                } else {
                    Vec::new()
                };
                let mut dw = vec![0.; width];
                let mut db = vec![0.; width];
                for ((row, g), &(mean, inv)) in input
                    .chunks_exact(width)
                    .zip(grad.chunks_exact(width))
                    .zip(&stats)
                {
                    let mut sum = 0.;
                    let mut dot = 0.;
                    for j in 0..width {
                        let z = (row[j] as f64 - mean) * inv;
                        dw[j] += g[j] * z as f32;
                        db[j] += g[j];
                        let dz = (g[j] * w[j]) as f64;
                        sum += dz;
                        dot += dz * z;
                    }
                    if need_dx {
                        for j in 0..width {
                            let z = (row[j] as f64 - mean) * inv;
                            dx.push(
                                (inv * ((g[j] * w[j]) as f64 - (sum + z * dot) / count)) as f32,
                            );
                        }
                    }
                }
                vec![dx, dw, db]
            },
            move |args, g| norm_grad(args, g, eps, &Normalization::Layer),
        ))
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        vec![&self.weight, &self.bias]
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        vec![&mut self.weight, &mut self.bias]
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        vec![("weight".into(), &self.weight), ("bias".into(), &self.bias)]
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
}

impl fmt::Display for LayerNorm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LayerNorm({:?}, eps={})", self.weight.shape(), self.eps)
    }
}

/// Apply softmax(Q Kᵀ / √d) V, optionally restricting each query to keys up to
/// its position. Leading batch and head dimensions must match. The query length
/// may differ from the key length and the value width may differ from d.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    is_causal: bool,
) -> Result<Tensor, String> {
    attention(query, key, value, is_causal, 0., false)
}

fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    p: f32,
    training: bool,
) -> Result<Tensor, String> {
    if q.ndim < 2 || k.ndim != q.ndim || v.ndim != q.ndim {
        return Err("expected query, key and value with rank >= 2 and equal ranks".into());
    }
    let batch = q.ndim - 2;
    if q.shape()[..batch] != k.shape()[..batch]
        || q.shape()[..batch] != v.shape()[..batch]
        || q.size(-1) != k.size(-1)
        || k.size(-2) != v.size(-2)
        || q.size(-1) == 0
        || k.size(-2) == 0
    {
        return Err("incompatible query, key and value shapes".into());
    }
    let scale = (q.size(-1) as f32).sqrt().recip();
    let scores = q.matmul_t(k);
    let logits = if causal {
        // Fuse scaling with the triangular mask and avoid a separate [L,S] tensor.
        let (l, s) = (q.size(-2), k.size(-2));
        let mask = move |data: &[f32], fill: f32| {
            let mut out = vec![fill; data.len()];
            for (i, (row, dst)) in data
                .chunks_exact(s)
                .zip(out.chunks_exact_mut(s))
                .enumerate()
            {
                let visible = (i % l + 1).min(s);
                for (z, &x) in dst[..visible].iter_mut().zip(row) {
                    *z = x * scale;
                }
            }
            out
        };
        linearized(
            mask(&scores.data(), f32::NEG_INFINITY),
            scores.shape(),
            &scores,
            move |g| mask(g, 0.),
            move |g| mask(g, 0.),
        )
    } else {
        scores.scalar_mul(scale)
    };
    let weights = logits.softmax(-1);
    let weights = if training && p > 0. {
        dropout(&weights, p, true)
    } else {
        weights
    };
    Ok(weights.matmul(v))
}

/// Batch-first multi-head attention with PyTorch-compatible parameter names.
/// Pass one input for self-attention, or query, key and value for cross-attention.
/// Accepts `[batch, length, embedding]` and `[length, embedding]` inputs.
pub struct MultiheadAttention {
    pub in_proj_weight: ParameterTensor,
    pub in_proj_bias: ParameterTensor,
    pub out_proj: Linear,
    heads: usize,
    causal: bool,
    dropout: f32,
}

impl MultiheadAttention {
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        assert!(num_heads > 0 && embed_dim > 0 && embed_dim.is_multiple_of(num_heads));
        let out_proj = Linear::new(embed_dim, embed_dim, true);
        out_proj
            .bias
            .as_ref()
            .unwrap()
            .data()
            .update_data(|bias| bias.fill(0.));
        let bound = (1.5 / embed_dim as f32).sqrt();
        Self {
            in_proj_weight: ParameterTensor::uniform(&[3 * embed_dim, embed_dim], bound),
            in_proj_bias: ParameterTensor::from_tensor(Tensor::full(&[3 * embed_dim], 0.)),
            out_proj,
            heads: num_heads,
            causal: false,
            dropout: 0.,
        }
    }

    pub fn causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    pub fn dropout(mut self, p: f32) -> Self {
        assert!((0.0..=1.).contains(&p));
        self.dropout = p;
        self
    }
}

impl Module for MultiheadAttention {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        let (q, k, v) = match *inputs {
            [x] => (x, x, x),
            [q, k, v] => (q, k, v),
            _ => return Err("MultiheadAttention expects one or three inputs".into()),
        };
        let d = self.out_proj.input_dim;
        if !(2..=3).contains(&q.ndim)
            || inputs.iter().any(|x| {
                x.ndim != q.ndim || x.size(-1) != d || (q.ndim == 3 && x.size(0) != q.size(0))
            })
            || k.size(-2) != v.size(-2)
        {
            return Err("invalid input shape for MultiheadAttention".into());
        }
        let n = if q.ndim == 2 { 1 } else { q.size(0) };
        let split = |x: Tensor| {
            x.reshape(&[n, x.size(-2), self.heads, d / self.heads])
                .transpose_dims(1, 2)
        };
        let w = self.in_proj_weight.data();
        let b = self.in_proj_bias.data();
        let (queries, keys, values) = if inputs.len() == 1 {
            // One projection for all three paths in self-attention.
            let packed = q.linear(w, Some(b));
            let project = |i: usize| split(packed.narrow(-1, i * d, d));
            (project(0), project(1), project(2))
        } else {
            let project = |x: &Tensor, i: usize| {
                split(x.linear(&w.narrow(0, i * d, d), Some(&b.narrow(0, i * d, d))))
            };
            (project(q, 0), project(k, 1), project(v, 2))
        };
        let y = attention(
            &queries,
            &keys,
            &values,
            self.causal,
            self.dropout,
            self.is_training(),
        )?;
        self.out_proj
            .apply(&y.transpose_dims(1, 2).reshape(q.shape()))
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        let mut params: Vec<&dyn Parameter> = vec![&self.in_proj_weight, &self.in_proj_bias];
        params.extend(self.out_proj.parameters());
        params
    }
    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        let mut params: Vec<&mut dyn Parameter> =
            vec![&mut self.in_proj_weight, &mut self.in_proj_bias];
        params.extend(self.out_proj.parameters_mut());
        params
    }
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        let mut params: Vec<(String, &dyn Parameter)> = vec![
            ("in_proj_weight".into(), &self.in_proj_weight),
            ("in_proj_bias".into(), &self.in_proj_bias),
        ];
        params.extend(
            self.out_proj
                .named_parameters()
                .into_iter()
                .map(|(k, p)| (format!("out_proj.{k}"), p)),
        );
        params
    }
    fn modules(&self) -> Vec<&dyn Module> {
        vec![&self.out_proj]
    }
    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        vec![&mut self.out_proj]
    }
    fn is_training(&self) -> bool {
        self.out_proj.is_training()
    }
    fn set_training(&mut self, training: bool) {
        self.out_proj.set_training(training);
    }
}

impl fmt::Display for MultiheadAttention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MultiheadAttention(embed_dim={}, num_heads={}, causal={}, dropout={})",
            self.out_proj.input_dim, self.heads, self.causal, self.dropout
        )
    }
}
