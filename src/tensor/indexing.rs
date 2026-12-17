use super::{axis, elementwise::Broadcast, numel, Node, Tensor};
use crate::autograd::Rule;
use std::sync::{Arc, RwLock};

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut stride = 1;
    let mut strides = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        stride *= shape[i];
    }
    strides
}

pub(super) fn permute(x: &[f32], shape: &[usize], order: &[usize]) -> Vec<f32> {
    if x.is_empty() {
        return vec![];
    }
    let mut out = vec![0.; x.len()];
    if order == [1, 0] {
        let (m, n) = (shape[0], shape[1]);
        for j in (0..n).step_by(32) {
            for row in (0..m).step_by(32) {
                for i in row..(row + 32).min(m) {
                    for k in j..(j + 32).min(n) {
                        out[k * m + i] = x[i * n + k];
                    }
                }
            }
        }
    } else {
        let strides = strides(shape);
        let prefix = order
            .iter()
            .enumerate()
            .rposition(|(i, &d)| i != d)
            .map_or(0, |i| i + 1);
        let block = numel(&shape[prefix..]);
        for (mut i, chunk) in out.chunks_exact_mut(block).enumerate() {
            let mut offset = 0;
            for &d in order[..prefix].iter().rev() {
                offset += i % shape[d] * strides[d];
                i /= shape[d];
            }
            chunk.copy_from_slice(&x[offset..offset + block]);
        }
    }
    out
}

impl Tensor {
    pub(super) fn physical_shape(&self) -> Vec<usize> {
        let mut shape = self.shape.clone();
        if let Some(axes) = &self.axes {
            for (i, &d) in axes.iter().enumerate() {
                shape[d] = self.shape[i];
            }
        }
        shape
    }
    pub(super) fn inverse_axes(&self) -> Vec<usize> {
        let mut inverse = vec![0; self.ndim];
        for (i, &d) in self.axes.as_ref().unwrap().iter().enumerate() {
            inverse[d] = i;
        }
        inverse
    }
    pub fn strides(&self) -> Vec<usize> {
        let strides = strides(&self.physical_shape());
        match &self.axes {
            Some(axes) => axes.iter().map(|&d| strides[d]).collect(),
            None => strides,
        }
    }
    pub fn is_contiguous(&self) -> bool {
        self.axes.is_none()
    }
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            self.clone()
        } else {
            self.reshape(self.shape())
        }
    }
    /// Reshape shares storage when contiguous and materializes a permutation otherwise.
    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(numel(shape), self.numel, "reshape changes element count");
        Self::build(
            if self.is_contiguous() {
                self.storage.clone()
            } else {
                Arc::new(RwLock::new(self.logical_storage()))
            },
            shape,
            Node::native(&[self], |g| vec![g.clone()]),
            None,
        )
        .with_rule(Rule::Reshape)
    }
    /// Like reshape, with one optional inferred dimension (`-1`).
    pub fn view(&self, shape: &[isize]) -> Self {
        let mut infer = None;
        let mut dims: Vec<_> = shape
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                if d == -1 {
                    assert!(infer.replace(i).is_none(), "multiple inferred dimensions");
                    1
                } else {
                    usize::try_from(d).expect("invalid dimension")
                }
            })
            .collect();
        if let Some(i) = infer {
            let n = numel(&dims);
            assert_ne!(n, 0, "ambiguous inferred dimension");
            dims[i] = self.numel / n;
        }
        self.reshape(&dims)
    }
    pub fn flatten(&self, start: i32, end: i32) -> Self {
        if self.ndim == 0 {
            axis(start, 1);
            axis(end, 1);
            return self.reshape(&[1]);
        }
        let (start, end) = (axis(start, self.ndim), axis(end, self.ndim));
        assert!(start <= end, "flatten start must not exceed end");
        let mut shape = self.shape.clone();
        shape.splice(start..=end, [numel(&self.shape[start..=end])]);
        self.reshape(&shape)
    }
    pub fn unsqueeze(&self, dim: i32) -> Self {
        let mut shape = self.shape.clone();
        shape.insert(axis(dim, self.ndim + 1), 1);
        self.reshape(&shape)
    }
    pub fn squeeze(&self) -> Self {
        let mut shape = self.shape.clone();
        shape.retain(|&d| d != 1);
        self.reshape(&shape)
    }
    pub fn squeeze_dim(&self, dim: i32) -> Self {
        if self.ndim == 0 {
            axis(dim, 1);
            return self.reshape(&[]);
        }
        let mut shape = self.shape.clone();
        let d = axis(dim, self.ndim);
        if shape[d] == 1 {
            shape.remove(d);
        }
        self.reshape(&shape)
    }
    pub fn transpose(&self) -> Self {
        assert_eq!(self.ndim, 2, "transpose requires a matrix");
        self.permute(&[1, 0])
    }
    pub fn transpose_dims(&self, a: i32, b: i32) -> Self {
        if self.ndim == 0 {
            axis(a, 1);
            axis(b, 1);
            return self.reshape(&[]);
        }
        let mut order: Vec<_> = (0..self.ndim).collect();
        order.swap(axis(a, self.ndim), axis(b, self.ndim));
        self.permute(&order)
    }
    pub fn permute(&self, order: &[usize]) -> Self {
        assert_eq!(order.len(), self.ndim, "wrong number of dimensions");
        let mut inverse = vec![usize::MAX; self.ndim];
        for (i, &d) in order.iter().enumerate() {
            assert!(
                d < self.ndim && inverse[d] == usize::MAX,
                "invalid permutation"
            );
            inverse[d] = i;
        }
        let shape: Vec<_> = order.iter().map(|&d| self.shape[d]).collect();
        let axes: Box<[_]> = order
            .iter()
            .map(|&i| self.axes.as_ref().map_or(i, |a| a[i]))
            .collect();
        let contiguous = self.numel == 0
            || axes
                .iter()
                .zip(&shape)
                .filter_map(|(&i, &size)| (size > 1).then_some(i))
                .is_sorted();
        let saved = shape.clone();
        let inverse: Arc<[usize]> = inverse.into();
        let undo = inverse.clone();
        let node = Node::record(&[self], move |g| vec![permute(g, &saved, &inverse)]);
        Self::build(
            self.storage.clone(),
            &shape,
            node,
            (!contiguous).then_some(axes),
        )
        .with_rule(Rule::Permute(undo))
    }
    pub fn expand(&self, shape: &[usize]) -> Self {
        numel(shape);
        let plan = Broadcast::new(self.shape(), shape);
        assert_eq!(plan.shape, shape, "invalid expansion");
        let x = self.data();
        let mut out = Vec::with_capacity(numel(shape));
        plan.blocks(|a, _, n| out.extend_from_slice(&x[a..a + n]));
        let len = self.numel;
        Self::from_op(out, shape, &[self], move |g| {
            let mut dx = vec![0.; len];
            let mut offset = 0;
            plan.blocks(|a, _, n| {
                crate::autograd::accumulate(&mut dx[a..a + n], &g[offset..offset + n]);
                offset += n;
            });
            vec![dx]
        })
        .with_rule(Rule::Expand)
    }
    pub fn narrow(&self, dim: i32, start: usize, length: usize) -> Self {
        let d = axis(dim, self.ndim);
        assert!(
            start <= self.shape[d] && length <= self.shape[d] - start,
            "narrow out of bounds"
        );
        let inner = numel(&self.shape[d + 1..]);
        let outer = numel(&self.shape[..d]);
        let mut shape = self.shape.clone();
        shape[d] = length;
        if numel(&shape) == 0 {
            return self.select_blocks(&shape, vec![], 0);
        }
        let step = self.shape[d] * inner;
        let offsets = (0..outer).map(|i| i * step + start * inner).collect();
        self.select_blocks(&shape, offsets, length * inner)
    }
    pub fn index_select(&self, dim: i32, indices: &[usize]) -> Self {
        let d = axis(dim, self.ndim.max(1));
        if self.ndim == 0 {
            assert_eq!(indices, &[0], "a scalar accepts exactly one index, zero");
            return self.select_blocks(&[], vec![0], 1);
        }
        let inner = numel(&self.shape[d + 1..]);
        let outer = numel(&self.shape[..d]);
        let mut shape = self.shape.clone();
        shape[d] = indices.len();
        let width = self.shape[d];
        assert!(indices.iter().all(|&i| i < width), "index out of bounds");
        if numel(&shape) == 0 {
            return self.select_blocks(&shape, vec![], 0);
        }
        let offsets = (0..outer)
            .flat_map(|row| indices.iter().map(move |&i| (row * width + i) * inner))
            .collect();
        self.select_blocks(&shape, offsets, inner)
    }
    /// Gather along one dimension. Indices are laid out in row-major output order.
    pub fn gather(&self, dim: i32, indices: &[usize], shape: &[usize]) -> Self {
        let d = axis(dim, self.ndim.max(1));
        assert_eq!(indices.len(), numel(shape));
        // An empty index produces its own shape without reading the input.
        if indices.is_empty() {
            return self.select_blocks(shape, vec![], 0);
        }
        assert_eq!(shape.len().max(1), self.ndim.max(1));
        if self.ndim == 0 || shape.is_empty() {
            assert!(
                indices.iter().all(|&i| i < self.numel),
                "index out of bounds"
            );
            return self.select_blocks(shape, indices.to_vec(), 1);
        }
        assert!(shape
            .iter()
            .enumerate()
            .all(|(i, &n)| i == d || n <= self.shape[i]));
        let strides = strides(self.shape());
        let offsets = indices
            .iter()
            .enumerate()
            .map(|(mut i, &index)| {
                assert!(index < self.shape[d], "index out of bounds");
                let mut offset = 0;
                for j in (0..self.ndim).rev() {
                    offset += strides[j] * if j == d { index } else { i % shape[j] };
                    i /= shape[j];
                }
                offset
            })
            .collect();
        self.select_blocks(shape, offsets, 1)
    }
    fn select_blocks(&self, shape: &[usize], offsets: Vec<usize>, block: usize) -> Self {
        let x = self.raw_data();
        let len = self.numel;
        let mut out = Vec::with_capacity(numel(shape));
        if self.is_contiguous() {
            for &o in &offsets {
                out.extend_from_slice(&x[o..o + block]);
            }
        } else {
            // Read just the selected values from a strided view. Saved offsets
            // stay in logical coordinates for the inverse permutation in backward.
            let strides = self.strides();
            for &o in &offsets {
                for mut pos in o..o + block {
                    let mut index = 0;
                    for d in (0..self.ndim).rev() {
                        index += pos % self.shape[d] * strides[d];
                        pos /= self.shape[d];
                    }
                    out.push(x[index]);
                }
            }
        }
        let offsets: Arc<[usize]> = offsets.into();
        let saved = offsets.clone();
        Self::from_op(out, shape, &[self], move |g| {
            let mut dx = vec![0.; len];
            for (i, &o) in offsets.iter().enumerate() {
                crate::autograd::accumulate(&mut dx[o..o + block], &g[i * block..(i + 1) * block]);
            }
            vec![dx]
        })
        .with_rule(Rule::Select(saved, block))
    }
    pub fn cat(inputs: &[&Self], dim: i32) -> Self {
        // A one-dimensional empty tensor is allowed alongside tensors of
        // any rank. It contributes no values, but keeps its gradient edge.
        let first = inputs
            .iter()
            .find(|x| x.shape() != [0])
            .or_else(|| inputs.first())
            .expect("cat requires at least one tensor");
        let d = axis(dim, first.ndim);
        let mut shape = first.shape.clone();
        shape[d] = 0;
        let outer = numel(&shape[..d]);
        let inner = numel(&shape[d + 1..]);
        let mut blocks = Vec::with_capacity(inputs.len());
        for x in inputs {
            if x.shape() == [0] {
                blocks.push(0);
                continue;
            }
            assert_eq!(x.ndim, shape.len());
            assert_eq!(x.shape[..d], shape[..d]);
            assert_eq!(x.shape[d + 1..], shape[d + 1..]);
            shape[d] = shape[d]
                .checked_add(x.shape[d])
                .expect("cat dimension overflow");
            blocks.push(x.shape[d] * inner);
        }
        let mut data = Vec::with_capacity(numel(&shape));
        let xs: Vec<_> = inputs.iter().map(|x| x.data()).collect();
        for row in 0..outer {
            for (x, &size) in xs.iter().zip(&blocks) {
                data.extend_from_slice(&x[row * size..(row + 1) * size]);
            }
        }
        Self::from_op(data, &shape, inputs, move |g| {
            let mut parts: Vec<_> = blocks
                .iter()
                .map(|&size| Vec::with_capacity(outer * size))
                .collect();
            let mut offset = 0;
            for _ in 0..outer {
                for (part, &size) in parts.iter_mut().zip(&blocks) {
                    part.extend_from_slice(&g[offset..offset + size]);
                    offset += size;
                }
            }
            parts
        })
        .with_rule(Rule::Cat(dim))
    }
    pub fn stack(inputs: &[&Self], dim: i32) -> Self {
        let expanded: Vec<_> = inputs.iter().map(|x| x.unsqueeze(dim)).collect();
        Self::cat(&expanded.iter().collect::<Vec<_>>(), dim)
    }
    pub fn split(&self, size: usize, dim: i32) -> Vec<Self> {
        assert!(size > 0);
        let n = self.size(dim);
        if n == 0 {
            return vec![self.narrow(dim, 0, 0)];
        }
        (0..n)
            .step_by(size)
            .map(|start| self.narrow(dim, start, size.min(n - start)))
            .collect()
    }
}
