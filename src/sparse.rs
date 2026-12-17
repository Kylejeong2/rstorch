//! Two-dimensional CPU sparse tensors with gradients for the stored f32 values.
//!
//! ```
//! use rstorch::{sparse::SparseMatrix, Tensor};
//!
//! let values = Tensor::of_slice(&[2., 1., 3.]).with_grad();
//! let a = SparseMatrix::coo(&[0, 1, 0], &[1, 0, 1], &values, [2, 2])?;
//! let y = a.to_csr()?.matmul(&Tensor::of_slice(&[4., 5.]))?;
//! assert_eq!(y.to_vec(), [25., 4.]);
//! y.sum_all().backward();
//! assert_eq!(values.grad().unwrap().to_vec(), [5., 4., 5.]);
//! # Ok::<(), String>(())
//! ```

use crate::{Device, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
enum Rows {
    Coordinates(Arc<[usize]>),
    Offsets(Arc<[usize]>),
}

impl Rows {
    // Visit (position in the values vector, row) without expanding CSR indices.
    fn visit(&self, mut f: impl FnMut(usize, usize)) {
        match self {
            Self::Coordinates(rows) => {
                for (i, &r) in rows.iter().enumerate() {
                    f(i, r);
                }
            }
            Self::Offsets(offsets) => {
                for (r, pair) in offsets.windows(2).enumerate() {
                    for i in pair[0]..pair[1] {
                        f(i, r);
                    }
                }
            }
        }
    }
}

/// A sparse matrix in coordinate (COO) or compressed sparse row (CSR) format.
/// Cloning shares the immutable indices and the original values tensor.
#[derive(Clone, Debug)]
pub struct SparseMatrix {
    shape: [usize; 2],
    rows: Rows,
    columns: Arc<[usize]>,
    values: Tensor,
}

fn validate(columns: &[usize], values: &Tensor, width: usize) -> Result<(), String> {
    if values.device_type() != Device::Cpu {
        return Err("sparse matrices require CPU values".into());
    }
    if values.shape() != [columns.len()] {
        return Err("expected one scalar per sparse entry".into());
    }
    if columns.iter().any(|&c| c >= width) {
        return Err("column index out of bounds".into());
    }
    Ok(())
}

fn zeros(rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    // A valid sparse shape can be too large for a dense result.
    if rows
        .max(1)
        .checked_mul(cols.max(1))
        .is_none_or(|n| n > isize::MAX as usize / size_of::<f32>())
    {
        return Err("dense output shape overflow".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(rows * cols)
        .map_err(|e| e.to_string())?;
    out.resize(rows * cols, 0.);
    Ok(out)
}

impl SparseMatrix {
    /// COO allows unsorted coordinates and duplicates. Repeated entries add.
    pub fn coo(
        rows: &[usize],
        columns: &[usize],
        values: &Tensor,
        shape: [usize; 2],
    ) -> Result<Self, String> {
        validate(columns, values, shape[1])?;
        if rows.len() != columns.len() || rows.iter().any(|&r| r >= shape[0]) {
            return Err("invalid COO row indices".into());
        }
        Ok(Self {
            shape,
            rows: Rows::Coordinates(rows.into()),
            columns: columns.into(),
            values: values.clone(),
        })
    }

    /// CSR requires nondecreasing row offsets from zero to nnz and strictly
    /// increasing columns within each row. For unsorted inputs use COO then
    /// [Self::to_csr] to sort and combine repeated coordinates.
    pub fn csr(
        offsets: &[usize],
        columns: &[usize],
        values: &Tensor,
        shape: [usize; 2],
    ) -> Result<Self, String> {
        validate(columns, values, shape[1])?;
        if shape[0].checked_add(1) != Some(offsets.len())
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&columns.len())
            || !offsets.is_sorted()
        {
            return Err("invalid CSR row offsets".into());
        }
        if offsets
            .windows(2)
            .any(|p| columns[p[0]..p[1]].windows(2).any(|c| c[0] >= c[1]))
        {
            return Err("CSR columns must increase strictly within each row".into());
        }
        Ok(Self {
            shape,
            rows: Rows::Offsets(offsets.into()),
            columns: columns.into(),
            values: values.clone(),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of stored values, including duplicates and explicit zeros.
    pub fn nnz(&self) -> usize {
        self.columns.len()
    }

    pub fn values(&self) -> &Tensor {
        &self.values
    }

    pub fn col_indices(&self) -> &[usize] {
        &self.columns
    }

    /// The row coordinate for each stored value in COO format.
    pub fn row_indices(&self) -> Option<&[usize]> {
        match &self.rows {
            Rows::Coordinates(rows) => Some(rows),
            Rows::Offsets(_) => None,
        }
    }

    /// The starting offset of each row and one final offset in CSR format.
    pub fn crow_indices(&self) -> Option<&[usize]> {
        match &self.rows {
            Rows::Coordinates(_) => None,
            Rows::Offsets(offsets) => Some(offsets),
        }
    }

    pub fn is_coalesced(&self) -> bool {
        self.row_indices().is_none_or(|rows| {
            (1..self.nnz()).all(|i| (rows[i - 1], self.columns[i - 1]) < (rows[i], self.columns[i]))
        })
    }

    /// Sort lexicographically and sum duplicates. If several entries cancel
    /// to zero, the merged entry and its gradient path remain present.
    pub fn coalesce(&self) -> Self {
        if self.is_coalesced() {
            return self.clone();
        }
        let rows = self.row_indices().expect("CSR is always coalesced");
        let values = self.values.data();
        let key = |&i: &usize| (rows[i], self.columns[i]);
        let mut order: Vec<_> = (0..self.nnz()).collect();
        order.sort_by_key(key);
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        let mut merged = vec![0; self.nnz()];
        for i in order {
            if r.last() != Some(&rows[i]) || c.last() != Some(&self.columns[i]) {
                r.push(rows[i]);
                c.push(self.columns[i]);
                v.push(0.);
            }
            merged[i] = v.len() - 1;
            v[merged[i]] += values[i];
        }
        let merged = std::sync::Arc::new(merged);
        let select = merged.clone();
        let values = Tensor::from_op_with_vjp(
            v,
            &[r.len()],
            &[&self.values],
            move |g| vec![merged.iter().map(|&i| g[i]).collect()],
            move |_, g| Ok(vec![g.index_select(0, &select)]),
        );
        Self {
            shape: self.shape,
            rows: Rows::Coordinates(r.into()),
            columns: c.into(),
            values,
        }
    }

    pub fn to_csr(&self) -> Result<Self, String> {
        let matrix = self.coalesce();
        let Some(rows) = matrix.row_indices() else {
            return Ok(matrix);
        };
        let len = self.shape[0]
            .checked_add(1)
            .ok_or("CSR row count overflow")?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(len).map_err(|e| e.to_string())?;
        offsets.resize(len, 0usize);
        for &r in rows {
            offsets[r + 1] += 1;
        }
        for r in 1..len {
            offsets[r] += offsets[r - 1];
        }
        Ok(Self {
            rows: Rows::Offsets(offsets.into()),
            ..matrix
        })
    }

    pub fn to_coo(&self) -> Self {
        let mut matrix = self.clone();
        if matches!(self.rows, Rows::Offsets(_)) {
            let mut rows = Vec::with_capacity(self.nnz());
            self.rows.visit(|_, r| rows.push(r));
            matrix.rows = Rows::Coordinates(rows.into());
        }
        matrix
    }

    /// Return a COO transpose. COO inputs only swap their two index handles.
    pub fn transpose(&self) -> Self {
        let mut matrix = self.to_coo();
        let Rows::Coordinates(rows) = &mut matrix.rows else {
            unreachable!()
        };
        std::mem::swap(rows, &mut matrix.columns);
        matrix.shape.swap(0, 1);
        matrix
    }

    /// Materialize the full matrix. Backward gathers one derivative per stored value.
    pub fn to_dense(&self) -> Result<Tensor, String> {
        let [m, n] = self.shape;
        let mut out = zeros(m, n)?;
        let values = self.values.data();
        let (rows, cols) = (self.rows.clone(), self.columns.clone());
        rows.visit(|i, r| out[r * n + cols[i]] += values[i]);
        let (saved_rows, saved_cols) = (rows.clone(), cols.clone());
        Ok(Tensor::from_op_with_vjp(
            out,
            &self.shape,
            &[&self.values],
            move |g| {
                let mut dv = vec![0.; cols.len()];
                rows.visit(|i, r| dv[i] = g[r * n + cols[i]]);
                vec![dv]
            },
            move |_, g| {
                let mut offsets = vec![0; saved_cols.len()];
                saved_rows.visit(|i, r| offsets[i] = r * n + saved_cols[i]);
                Ok(vec![g.reshape(&[g.numel]).index_select(0, &offsets)])
            },
        ))
    }

    /// Multiply by a dense vector or matrix. Both passes iterate over the stored
    /// entries directly. Neither allocates the full sparse operand.
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor, String> {
        if rhs.device_type() != Device::Cpu {
            return Err("sparse matmul requires a CPU right-hand side".into());
        }
        let [m, k] = self.shape;
        let (n, shape) = match *rhs.shape() {
            [r] if r == k => (1, vec![m]),
            [r, n] if r == k => (n, vec![m, n]),
            _ => {
                return Err(format!(
                    "expected a vector of length {k} or a matrix with {k} rows"
                ))
            }
        };
        let mut out = zeros(m, n)?;
        let (v, x) = (self.values.data(), rhs.data());
        let (rows, cols) = (self.rows.clone(), self.columns.clone());
        rows.visit(|i, r| {
            let src = &x[cols[i] * n..][..n];
            add_scaled(&mut out[r * n..][..n], src, v[i]);
        });
        // Save immutable snapshots only for the requested derivatives.
        let saved_x = self.values.requires_grad().then_some(x);
        let saved_v = rhs.requires_grad().then_some(v);
        let count = rhs.numel;
        let (saved_rows, saved_cols) = (rows.clone(), cols.clone());
        Ok(Tensor::from_op_with_vjp(
            out,
            &shape,
            &[&self.values, rhs],
            move |g| {
                let mut dv = vec![0.; if saved_x.is_some() { cols.len() } else { 0 }];
                let mut dx = vec![0.; if saved_v.is_some() { count } else { 0 }];
                rows.visit(|i, r| {
                    let dy = &g[r * n..][..n];
                    if let Some(x) = &saved_x {
                        dv[i] = dy
                            .iter()
                            .zip(&x[cols[i] * n..][..n])
                            .map(|(a, b)| a * b)
                            .sum();
                    }
                    if let Some(v) = &saved_v {
                        add_scaled(&mut dx[cols[i] * n..][..n], dy, v[i]);
                    }
                });
                vec![dv, dx]
            },
            move |args, g| {
                // dV is a row-wise dot product at each stored entry. Keep
                // dX sparse on the left so repeated derivatives scale with nnz.
                let matrix = SparseMatrix {
                    shape: [m, k],
                    rows: saved_rows.clone(),
                    columns: saved_cols.clone(),
                    values: args[0].clone(),
                };
                let coo = matrix.to_coo();
                let dy = g
                    .reshape(&[m, n])
                    .index_select(0, coo.row_indices().unwrap());
                let x = args[1].reshape(&[k, n]).index_select(0, &saved_cols);
                let dv = dy.mul(&x).sum_dim(1, false);
                let dx = matrix.transpose().matmul(g)?;
                Ok(vec![dv, dx])
            },
        ))
    }
}

fn add_scaled(out: &mut [f32], x: &[f32], scale: f32) {
    for (y, &a) in out.iter_mut().zip(x) {
        *y += scale * a;
    }
}
