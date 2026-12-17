//! Differentiable small dense linear algebra on square matrices and batches.
//! Factorization and triangular solves use f64 internally.

use crate::Tensor;

fn size(a: &Tensor) -> Result<usize, String> {
    match a.shape() {
        &[n, m] if n == m => Ok(n),
        shape => Err(format!("expected a square matrix [n, n], got {shape:?}")),
    }
}

fn finite(t: &Tensor) -> Result<Vec<f64>, String> {
    let data = t.data();
    if data.iter().any(|v| !v.is_finite()) {
        return Err("linear algebra requires finite inputs".into());
    }
    Ok(data.iter().map(|&x| f64::from(x)).collect())
}

fn checked_output(x: &[f64]) -> Result<Vec<f32>, String> {
    if x.iter().any(|&value| !(value as f32).is_finite()) {
        return Err("result exceeds the finite f32 range".into());
    }
    Ok(x.iter().map(|&v| v as f32).collect())
}

enum Triangle {
    UnitLower,
    Lower,
    Upper,
}

// In-place substitution on all columns of the right hand side, including
// transposed solves that reuse the factors from the forward pass.
fn triangular(a: &[f64], n: usize, b: &mut [f64], cols: usize, kind: Triangle, transpose: bool) {
    let forward = matches!(kind, Triangle::Upper) == transpose;
    for step in 0..n {
        let i = if forward { step } else { n - step - 1 };
        let solved = if forward { 0..i } else { i + 1..n };
        for j in solved {
            let value = if transpose {
                a[j * n + i]
            } else {
                a[i * n + j]
            };
            for c in 0..cols {
                b[i * cols + c] -= value * b[j * cols + c];
            }
        }
        if !matches!(kind, Triangle::UnitLower) {
            for c in 0..cols {
                b[i * cols + c] /= a[i * n + i];
            }
        }
    }
}

fn swap_rows(a: &mut [f64], cols: usize, i: usize, j: usize) {
    if i != j {
        for c in 0..cols {
            a.swap(i * cols + c, j * cols + c);
        }
    }
}

enum Rank {
    Full,
    MissingOne(usize),
    MissingMultiple,
}

struct Lu {
    n: usize,
    data: Vec<f64>,
    swaps: Vec<(usize, usize)>,
    sign: f64,
    rank: Rank,
}

impl Lu {
    // Standard partial pivoting. Compare cancellation residuals to the
    // elimination terms, avoiding an absolute cutoff on small-scale matrices.
    fn pivot(&self, k: usize, rows: &[f64], column: f64) -> Option<usize> {
        let n = self.n;
        let a = &self.data;
        let mut max = 0.;
        let mut pivot = None;
        for i in k..n {
            let v = a[i * n + k].abs();
            if v > max {
                let scale = (0..k)
                    .map(|j| (a[i * n + j] * a[j * n + k]).abs())
                    .sum::<f64>();
                // A zero entry can pick up roundoff even if every local
                // elimination term is tiny. Use the smaller of the original
                // row and column scales as a floor for this error estimate.
                let tolerance = n as f64 * f64::EPSILON * scale.max(rows[i].min(column));
                if v > tolerance {
                    max = v;
                    pivot = Some(i);
                }
            }
        }
        pivot
    }

    fn factor(a: &Tensor) -> Result<Self, String> {
        let n = size(a)?;
        let mut lu = Self {
            n,
            data: finite(a)?,
            swaps: Vec::new(),
            sign: 1.,
            rank: Rank::Full,
        };
        let mut rows = vec![0f64; n];
        let mut columns = vec![0f64; n];
        for (i, row) in rows.iter_mut().enumerate() {
            for (j, col) in columns.iter_mut().enumerate() {
                let value = lu.data[i * n + j].abs();
                *row = row.max(value);
                *col = col.max(value);
            }
        }
        for k in 0..n {
            // The determinant gradient also needs the nonsingular (n-1) minor
            // when exactly one pivot vanishes. Defer that column to the end.
            if k + 1 == n && matches!(lu.rank, Rank::MissingOne(_)) {
                break;
            }
            let mut pivot = lu.pivot(k, &rows, columns[k]);
            if pivot.is_none() && matches!(lu.rank, Rank::Full) {
                lu.rank = Rank::MissingOne(k);
                if k + 1 == n {
                    break;
                }
                for i in 0..n {
                    lu.data.swap(i * n + k, i * n + n - 1);
                }
                columns.swap(k, n - 1);
                lu.sign = -lu.sign;
                pivot = lu.pivot(k, &rows, columns[k]);
            }
            let Some(row) = pivot else {
                lu.rank = Rank::MissingMultiple;
                return Ok(lu);
            };
            if row != k {
                swap_rows(&mut lu.data, n, row, k);
                rows.swap(row, k);
                lu.sign = -lu.sign;
                lu.swaps.push((row, k));
            }
            let data = &mut lu.data;
            for i in k + 1..n {
                data[i * n + k] /= data[k * n + k];
                let factor = data[i * n + k];
                for j in k + 1..n {
                    data[i * n + j] -= factor * data[k * n + j];
                }
            }
        }
        Ok(lu)
    }

    fn solve(&self, b: &mut [f64], cols: usize) {
        for &(i, j) in &self.swaps {
            swap_rows(b, cols, i, j);
        }
        triangular(&self.data, self.n, b, cols, Triangle::UnitLower, false);
        triangular(&self.data, self.n, b, cols, Triangle::Upper, false);
    }

    fn solve_transpose(&self, b: &mut [f64], cols: usize) {
        triangular(&self.data, self.n, b, cols, Triangle::Upper, true);
        triangular(&self.data, self.n, b, cols, Triangle::UnitLower, true);
        for &(i, j) in self.swaps.iter().rev() {
            swap_rows(b, cols, i, j);
        }
    }

    fn signed_product(&self, count: usize) -> f64 {
        let diagonal = (0..count).map(|i| self.data[i * self.n + i]);
        let product = self.sign * diagonal.clone().product::<f64>();
        if product.is_finite() && product != 0. {
            return product;
        }
        // Mixed very large and small pivots may overflow an intermediate
        // product even when the final determinant is representable.
        let sign = self.sign * diagonal.clone().map(f64::signum).product::<f64>();
        sign * diagonal.map(|v| v.abs().ln()).sum::<f64>().exp()
    }

    fn cofactor(&self, scale: f64) -> Vec<f64> {
        let n = self.n;
        let mut out = vec![0.; n * n];
        match self.rank {
            Rank::Full => {
                let value = self.signed_product(n) * scale;
                for i in 0..n {
                    out[i * n + i] = value;
                }
                self.solve_transpose(&mut out, n);
            }
            Rank::MissingOne(col) => {
                // At rank n-1, the cofactor matrix is the signed minor times
                // the outer product of the left and right null vectors. This
                // avoids dividing by the zero pivot or computing n² minors.
                let mut left = vec![0.; n];
                left[n - 1] = self.signed_product(n - 1) * scale;
                triangular(&self.data, n, &mut left, 1, Triangle::UnitLower, true);
                for &(i, j) in self.swaps.iter().rev() {
                    left.swap(i, j);
                }
                let mut right = vec![0.; n];
                right[n - 1] = 1.;
                for i in (0..n - 1).rev() {
                    let dot = (i + 1..n)
                        .map(|j| self.data[i * n + j] * right[j])
                        .sum::<f64>();
                    right[i] = -dot / self.data[i * n + i];
                }
                right.swap(n - 1, col);
                for i in 0..n {
                    for j in 0..n {
                        out[i * n + j] = left[i] * right[j];
                    }
                }
            }
            Rank::MissingMultiple => {} // Every (n-1) minor vanishes.
        }
        out
    }
}

/// Solve `A X = B` with `A: [n,n]`, `B: [n]` or `B: [n,k]`.
/// Returns an error for singular systems, invalid shapes and nonfinite values.
pub fn solve(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let n = size(a)?;
    if a.device_type() != b.device_type() {
        return Err("solve requires both inputs on the same device".into());
    }
    let cols = match b.shape() {
        &[rows] if rows == n => 1,
        &[rows, cols] if rows == n => cols,
        shape => return Err(format!("expected RHS [{n}] or [{n}, k], got {shape:?}")),
    };
    let mut x = finite(b)?;
    let lu = Lu::factor(a)?;
    if !matches!(lu.rank, Rank::Full) {
        return Err("cannot solve a singular linear system".into());
    }
    lu.solve(&mut x, cols);
    let (ga, gb) = (a.requires_grad(), b.requires_grad());
    Ok(Tensor::from_op_with_vjp(
        checked_output(&x)?,
        b.shape(),
        &[a, b],
        move |g| {
            // dB = A^{-T} dX and dA = -dB Xᵀ.
            let mut db: Vec<_> = g.iter().map(|&v| f64::from(v)).collect();
            lu.solve_transpose(&mut db, cols);
            let mut da = Vec::new();
            if ga {
                da.reserve(n * n);
                for i in 0..n {
                    for j in 0..n {
                        let dot = (0..cols)
                            .map(|c| db[i * cols + c] * x[j * cols + c])
                            .sum::<f64>();
                        da.push(-dot as f32);
                    }
                }
            }
            let db = if gb {
                db.into_iter().map(|v| v as f32).collect()
            } else {
                Vec::new()
            };
            vec![da, db]
        },
        move |inputs, g| {
            let (a, b) = (&inputs[0], &inputs[1]);
            let x = solve(a, b)?;
            let db = solve(&a.transpose(), g)?;
            let da = -db.reshape(&[n, cols]).matmul_t(&x.reshape(&[n, cols]));
            Ok(vec![da, db])
        },
    ))
}

/// Invert a nonsingular square matrix by solving against the identity.
pub fn inv(a: &Tensor) -> Result<Tensor, String> {
    solve(a, &Tensor::eye(size(a)?).to(a.device_type())?)
}

/// Scalar determinant. At singular matrices the gradient uses cofactors.
pub fn det(a: &Tensor) -> Result<Tensor, String> {
    let lu = Lu::factor(a)?;
    let d = if matches!(lu.rank, Rank::Full) {
        lu.signed_product(lu.n)
    } else {
        0.
    };
    Ok(Tensor::from_op_with_vjp(
        checked_output(&[d])?,
        &[],
        &[a],
        move |g| {
            vec![lu
                .cofactor(g[0] as f64)
                .into_iter()
                .map(|v| v as f32)
                .collect()]
        },
        move |inputs, g| {
            let a = &inputs[0];
            let n = a.shape[0];
            let cofactor = if n <= 1 {
                a.ones_like()?
            } else if (d as f32).is_normal() {
                let rhs = det(a)? * Tensor::eye(n).to(a.device_type())?;
                solve(&a.transpose(), &rhs)?
            } else {
                // The inverse formula is invalid at singular points and loses
                // precision on determinant underflow. Signed minors preserve
                // mixed partials even where every cofactor is zero.
                cofactor_minors(a, n)?
            };
            Ok(vec![g * cofactor])
        },
    ))
}

fn cofactor_minors(a: &Tensor, n: usize) -> Result<Tensor, String> {
    let indices: Vec<Vec<_>> = (0..n)
        .map(|skip| (0..n).filter(|&i| i != skip).collect())
        .collect();
    let mut minors = Vec::with_capacity(a.numel);
    for (i, rows) in indices.iter().enumerate() {
        let block = a.index_select(0, rows);
        for (j, cols) in indices.iter().enumerate() {
            let minor = det(&block.index_select(1, cols))?;
            minors.push(if (i + j) % 2 == 0 { minor } else { -minor });
        }
    }
    Ok(Tensor::stack(&minors.iter().collect::<Vec<_>>(), 0).reshape(a.shape()))
}

/// Lower Cholesky factor of a symmetric positive definite matrix.
/// Use the lower triangle, allowing roundoff in symmetric FP32 products.
/// Backward returns the symmetric gradient on the space of symmetric matrices.
pub fn cholesky(a: &Tensor) -> Result<Tensor, String> {
    let n = size(a)?;
    let mut l = finite(a)?;
    // A Gram product may round the two triangles independently. Bound the
    // error by the row norms before the factorization overwrites the diagonal.
    for i in 0..n {
        for j in 0..i {
            let scale = (l[i * n + i].abs() * l[j * n + j].abs()).sqrt();
            let tolerance = 2. * n as f64 * f64::from(f32::EPSILON) * scale;
            if (l[i * n + j] - l[j * n + i]).abs() > tolerance {
                return Err("Cholesky requires a symmetric matrix".into());
            }
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let dot = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            let residual = l[i * n + j] - dot;
            if i == j {
                if residual <= n as f64 * f64::EPSILON * dot {
                    return Err(format!("matrix is not positive definite at pivot {i}"));
                }
                l[i * n + i] = residual.sqrt();
            } else {
                l[i * n + j] = residual / l[j * n + j];
                l[j * n + i] = 0.;
            }
        }
    }
    Ok(Tensor::from_op_with_vjp(
        checked_output(&l)?,
        a.shape(),
        &[a],
        move |g| {
            // Symmetrize the lower triangle of Lᵀ dL, then solve on both sides.
            let mut da = vec![0.; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let value = (i..n)
                        .map(|k| l[k * n + i] * g[k * n + j] as f64)
                        .sum::<f64>()
                        * 0.5;
                    da[i * n + j] = value;
                    da[j * n + i] = value;
                }
            }
            triangular(&l, n, &mut da, n, Triangle::Lower, true);
            for i in 0..n {
                for j in 0..i {
                    da.swap(i * n + j, j * n + i);
                }
            }
            triangular(&l, n, &mut da, n, Triangle::Lower, true);
            vec![da.into_iter().map(|v| v as f32).collect()]
        },
        move |inputs, g| {
            let lt = cholesky(&inputs[0])?.transpose();
            let mut lower = vec![0.; n * n];
            for i in 0..n {
                lower[i * n..i * n + i].fill(1.);
                lower[i * n + i] = 0.5;
            }
            let mask = Tensor::from_vec(lower, &[n, n])?.to(lt.device_type())?;
            let half = lt.matmul(g) * mask;
            let symmetric = (&half + half.transpose()) * 0.5;
            let left = solve(&lt, &symmetric)?;
            Ok(vec![solve(&lt, &left.transpose())?])
        },
    ))
}

/// Euclidean norm of all elements, with the zero subgradient at the origin.
/// Higher derivatives at the origin are undefined and return an error.
pub fn vector_norm(x: &Tensor) -> Tensor {
    let values = x.data();
    let norm = values
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    Tensor::from_op_with_vjp(
        vec![norm as f32],
        &[],
        &[x],
        move |g| {
            let scale = if norm == 0. { 0. } else { g[0] as f64 / norm };
            vec![values.iter().map(|&v| (v as f64 * scale) as f32).collect()]
        },
        move |inputs, g| {
            let x = &inputs[0];
            if x.numel == 0 {
                return Ok(vec![x.zeros_like()?]);
            }
            if norm == 0. || !norm.is_finite() {
                return Err(
                    "vector_norm requires finite nonzero norm for higher derivatives".into(),
                );
            }
            // Normalize at a fixed scale to keep the squared denominator in
            // range when differentiating x / ||x|| again.
            let scaled = x / (norm as f32).clamp(f32::MIN_POSITIVE, f32::MAX);
            Ok(vec![g * (&scaled / vector_norm(&scaled))])
        },
    )
}

/// Solve independent systems with matching batch dimensions. For a matrix
/// batch `[..., n, n]` the right side is `[..., n]` or `[..., n, k]`.
pub fn batched_solve(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    batch(a, BatchOp::Solve(b))
}

/// Invert square matrices over any leading batch dimensions.
pub fn batched_inv(a: &Tensor) -> Result<Tensor, String> {
    batch(a, BatchOp::Inv)
}

/// Return one determinant per matrix, preserving leading batch dimensions.
pub fn batched_det(a: &Tensor) -> Result<Tensor, String> {
    batch(a, BatchOp::Det)
}

/// Return a lower Cholesky factor for every matrix in an SPD batch.
pub fn batched_cholesky(a: &Tensor) -> Result<Tensor, String> {
    batch(a, BatchOp::Cholesky)
}

#[derive(Clone, Copy)]
enum BatchOp<'a> {
    Solve(&'a Tensor),
    Inv,
    Det,
    Cholesky,
}

fn batch(a: &Tensor, op: BatchOp<'_>) -> Result<Tensor, String> {
    let [leading @ .., n, m] = a.shape() else {
        return Err("expected square matrices [..., n, n]".into());
    };
    if n != m {
        return Err("expected square matrices [..., n, n]".into());
    }
    let count = leading.iter().product::<usize>();
    let shape = match op {
        BatchOp::Solve(b) => {
            if a.device_type() != b.device_type() {
                return Err("solve requires both inputs on the same device".into());
            }
            if !matches!(b.shape().strip_prefix(leading), Some([rows] | [rows, _]) if rows == n) {
                return Err(format!(
                    "expected matching batch {leading:?} and RHS [{n}] or [{n}, k]"
                ));
            }
            if count == 0 || *n == 0 {
                // Keep both inputs connected to the empty output.
                return Ok(a.reshape(b.shape()) + b);
            }
            b.shape()
        }
        BatchOp::Det => leading,
        _ => a.shape(),
    };
    if count == 0 || *n == 0 {
        return Ok(if matches!(op, BatchOp::Det) {
            a.sum_dim(-1, false).sum_dim(-1, false) + 1.
        } else {
            a.reshape(shape)
        });
    }
    let xs = a.reshape(&[count, *n, *n]);
    let values = if let BatchOp::Solve(b) = op {
        let mut rhs_shape = vec![count];
        rhs_shape.extend_from_slice(&b.shape()[leading.len()..]);
        batch_range(&xs, BatchOp::Solve(&b.reshape(&rhs_shape)), 0)?
    } else {
        batch_range(&xs, op, 0)?
    };
    Ok(values.reshape(shape))
}

// Splitting in halves bounds the total scatter-add work at O(B log B).
// Narrowing each matrix from the entire batch would be quadratic in backward.
fn batch_range(a: &Tensor, op: BatchOp<'_>, first: usize) -> Result<Tensor, String> {
    let count = a.shape[0];
    if count == 1 {
        let x = a.squeeze_dim(0);
        let value = match op {
            BatchOp::Solve(b) => solve(&x, &b.squeeze_dim(0)),
            BatchOp::Inv => inv(&x),
            BatchOp::Det => det(&x),
            BatchOp::Cholesky => cholesky(&x),
        }
        .map_err(|e| format!("matrix {first} in batch: {e}"))?;
        return Ok(value.unsqueeze(0));
    }
    let part = |start, len| {
        let x = a.narrow(0, start, len);
        match op {
            BatchOp::Solve(b) => {
                batch_range(&x, BatchOp::Solve(&b.narrow(0, start, len)), first + start)
            }
            _ => batch_range(&x, op, first + start),
        }
    };
    let mid = count / 2;
    Ok(Tensor::cat(&[&part(0, mid)?, &part(mid, count - mid)?], 0))
}
