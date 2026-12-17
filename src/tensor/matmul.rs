#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod sme;

use super::{elementwise::Broadcast, numel, Tensor};
use gemm::Parallelism;
use rayon::prelude::*;

/// Physical data are contiguous. Transposes only exchange logical strides.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
    transposed: bool,
}

impl<'a> Matrix<'a> {
    fn new(data: &'a [f32], rows: usize, cols: usize) -> Self {
        assert_eq!(rows.checked_mul(cols), Some(data.len()));
        Self {
            data,
            rows,
            cols,
            transposed: false,
        }
    }
    fn t(self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
            transposed: !self.transposed,
            ..self
        }
    }
    fn strides(self) -> (isize, isize) {
        if self.transposed {
            (self.rows as isize, 1)
        } else {
            (1, self.cols as isize)
        }
    }
    fn mul_into(self, rhs: Self, dst: &mut [f32], accumulate: bool) {
        let (m, k, n) = (self.rows, self.cols, rhs.cols);
        let work = dst.len().saturating_mul(k);
        // A small projection runs faster on one Apple matrix unit than it
        // does when the pool has to coordinate packing and dispatch.
        let apple = cfg!(all(target_vendor = "apple", target_arch = "aarch64"));
        let threshold = if apple { 16_000_000 } else { 2_000_000 };
        if work < threshold || m.min(n) < 8 {
            return self.kernel(rhs, dst, accumulate, Parallelism::None);
        }
        if apple && !self.transposed && m >= 128 && n >= 64 {
            // Each worker owns complete rows. Keep inner GEMMs single-threaded.
            let workers = rayon::current_num_threads().min(8);
            let rows = m.div_ceil(workers).next_multiple_of(32).max(64);
            dst.par_chunks_mut(rows * n)
                .enumerate()
                .for_each(|(i, out)| {
                    let start = i * rows * k;
                    let count = out.len() / n;
                    let chunk = Matrix::new(&self.data[start..start + count * k], count, k);
                    chunk.kernel(rhs, out, accumulate, Parallelism::None);
                });
        } else {
            self.kernel(rhs, dst, accumulate, Parallelism::Rayon(0));
        }
    }
    fn kernel(self, rhs: Self, dst: &mut [f32], accumulate: bool, parallelism: Parallelism) {
        let (m, k, n) = (self.rows, self.cols, rhs.cols);
        assert_eq!(k, rhs.rows);
        assert_eq!(m.checked_mul(n), Some(dst.len()));
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let (ac, ar) = self.strides();
        let (bc, br) = rhs.strides();
        // SAFETY: Matrix::new checks both slice lengths. t() swaps dimensions
        // and strides, so accesses stay within each slice. dst has m*n elements
        // and is exclusively borrowed, initialized and disjoint from both inputs.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                dst.as_mut_ptr(),
                1,
                n as isize,
                accumulate,
                self.data.as_ptr(),
                ac,
                ar,
                rhs.data.as_ptr(),
                bc,
                br,
                if accumulate { 1. } else { 0. },
                1.,
                false,
                false,
                false,
                parallelism,
            );
        }
    }
}

struct Product {
    batch: Broadcast,
    m: usize,
    k: usize,
    n: usize,
    left_t: bool,
    right_t: bool,
}

impl Product {
    fn new(
        a: &[usize],
        b: &[usize],
        transpose: bool,
        left_t: bool,
        right_t: bool,
    ) -> (Self, Vec<usize>) {
        assert!(!a.is_empty() && !b.is_empty(), "matmul requires rank >= 1");
        let (ab, bb) = (
            &a[..a.len().saturating_sub(2)],
            &b[..b.len().saturating_sub(2)],
        );
        let (mut m, k) = if let [k] = a {
            (1, *k)
        } else {
            (a[a.len() - 2], a[a.len() - 1])
        };
        let (l, n) = if let [l] = b {
            (*l, 1)
        } else if transpose {
            (b[b.len() - 1], b[b.len() - 2])
        } else {
            (b[b.len() - 2], b[b.len() - 1])
        };
        assert_eq!(k, l, "incompatible matrix shapes {a:?} and {b:?}");
        let mut batch = Broadcast::new(ab, bb);
        let mut shape = batch.shape.clone();
        if a.len() > 1 {
            shape.push(m);
        }
        if b.len() > 1 {
            shape.push(n);
        }
        numel(&shape);
        // One GEMM for all tokens of a batched linear layer with shared weights.
        if bb.is_empty() && !ab.is_empty() && !left_t {
            m *= numel(ab);
            batch = Broadcast::new(&[], &[]);
        }
        (
            Self {
                batch,
                m,
                k,
                n,
                left_t,
                right_t: transpose ^ right_t,
            },
            shape,
        )
    }

    fn forward(&self, a: &[f32], b: &[f32], bias: Option<&Tensor>, len: usize) -> Vec<f32> {
        let Self { m, n, .. } = *self;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if bias.is_none() && self.batch.shape.is_empty() && !self.left_t && !self.right_t {
            if let Some(out) = sme::product(a, b, m, self.k, n) {
                return out;
            }
        }

        let mut out = vec![0.; len];
        if let Some(bias) = bias.filter(|_| n > 0) {
            let values = bias.data();
            for row in out.chunks_exact_mut(n) {
                row.copy_from_slice(&values);
            }
        }
        self.matrices(a, b, |left, right, _, _, o| {
            left.mul_into(right, &mut out[o..o + m * n], bias.is_some())
        });
        out
    }

    fn matrices(
        &self,
        a: &[f32],
        b: &[f32],
        mut f: impl FnMut(Matrix, Matrix, usize, usize, usize),
    ) {
        let Self { m, k, n, .. } = *self;
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let mut offset = 0;
        self.batch.blocks(|i, j, count| {
            for x in 0..count {
                let ia = (i + x) * m * k;
                let ib = (j + x) * k * n;
                let left = &a[ia..ia + m * k];
                let left = if self.left_t {
                    Matrix::new(left, k, m).t()
                } else {
                    Matrix::new(left, m, k)
                };
                let right = &b[ib..ib + k * n];
                let right = if self.right_t {
                    Matrix::new(right, n, k).t()
                } else {
                    Matrix::new(right, k, n)
                };
                f(left, right, ia, ib, offset);
                offset += m * n;
            }
        });
    }
}

impl Tensor {
    /// Vector dot, matrix-vector, matrix-matrix and broadcast batched products.
    pub fn matmul(&self, rhs: &Self) -> Self {
        self.product(rhs, false, None)
    }

    /// Multiply by the transposed last two dimensions without allocating a transpose.
    pub fn matmul_t(&self, rhs: &Self) -> Self {
        self.product(rhs, true, None)
    }

    /// Affine projection of the final dimension. GEMM accumulates directly into
    /// the bias-filled destination, including for batched inputs.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Self {
        if weight.ndim == 1 {
            let output = self.matmul(weight);
            return match bias {
                Some(b) => {
                    assert_eq!(b.ndim, 0, "expected scalar bias for a vector weight");
                    crate::amp::full_precision(|| output.add(b))
                }
                None => output,
            };
        }
        assert_eq!(weight.ndim, 2, "expected weight [out, in] or [in]");
        if let Some(b) = bias {
            assert_eq!(b.shape(), &[weight.shape[0]], "wrong bias shape");
        }
        self.product(weight, true, bias)
    }

    // GEMM can read the two most common layouts directly, including batched
    // transposes. More general permutations materialize in logical order.
    fn matrix_transposed(&self) -> bool {
        let n = self.ndim;
        self.axes.as_ref().is_some_and(|axes| {
            n >= 2 && axes[n - 2..] == [n - 1, n - 2] && axes[..n - 2].iter().copied().eq(0..n - 2)
        })
    }
    fn matrix_data(&self) -> (std::sync::Arc<Vec<f32>>, bool) {
        if self.matrix_transposed() {
            (self.raw_data(), true)
        } else {
            (self.data(), false)
        }
    }
    fn product(&self, rhs: &Self, transpose: bool, bias: Option<&Self>) -> Self {
        if self.device != "cpu" && self.numel > 0 && rhs.numel > 0 {
            let (plan, shape) = Product::new(
                self.shape(),
                rhs.shape(),
                transpose,
                self.matrix_transposed(),
                rhs.matrix_transposed(),
            );
            let (m, k, n) = (plan.m, plan.k, plan.n);
            let batch = numel(&shape) / (m * n);
            let (ba, bb) = (self.numel / (m * k), rhs.numel / (k * n));
            // Multi-axis partial broadcasts require nonuniform strides.
            if (ba == 1 || ba == batch) && (bb == 1 || bb == batch) {
                let spec = crate::device::Gemm {
                    m,
                    k,
                    n,
                    batch,
                    trans_a: plan.left_t,
                    trans_b: plan.right_t,
                    broadcast_a: ba < batch,
                    broadcast_b: bb < batch,
                };
                return self.gpu_product(rhs, transpose, bias, &shape, spec);
            }
        }
        let ((a, left_t), (b, right_t)) = (self.matrix_data(), rhs.matrix_data());
        let precision = crate::amp::current_precision();
        let (a, b) = (precision.operand(a), precision.operand(b));
        let (plan, shape) = Product::new(self.shape(), rhs.shape(), transpose, left_t, right_t);
        let (m, n, k) = (plan.m, plan.n, plan.k);
        let out = plan.forward(&a, &b, bias, numel(&shape));
        let (ga, gb) = (self.requires_grad(), rhs.requires_grad());
        let parents = [self, rhs, bias.unwrap_or(rhs)];
        let gbias = bias.map(|b| b.requires_grad());
        Self::from_op(
            out,
            &shape,
            &parents[..2 + usize::from(bias.is_some())],
            move |grad| {
                let mut da = vec![0.; if ga { a.len() } else { 0 }];
                let mut db = vec![0.; if gb { b.len() } else { 0 }];
                let rounded;
                let upstream = if precision == crate::amp::Precision::F32 {
                    grad
                } else {
                    rounded = precision.round(grad);
                    &rounded
                };
                plan.matrices(&a, &b, |left, right, i, j, o| {
                    let g = Matrix::new(&upstream[o..o + m * n], m, n);
                    if ga {
                        g.mul_into(right.t(), &mut da[i..i + m * k], true);
                    }
                    if gb {
                        let dst = &mut db[j..j + k * n];
                        if transpose {
                            g.t().mul_into(left, dst, true);
                        } else {
                            left.t().mul_into(g, dst, true);
                        }
                    }
                });
                if let Some(required) = gbias {
                    let mut dc = vec![0.; if required { n } else { 0 }];
                    if required && n > 0 {
                        for row in grad.chunks_exact(n) {
                            crate::autograd::accumulate(&mut dc, row);
                        }
                    }
                    vec![da, db, dc]
                } else {
                    vec![da, db]
                }
            },
        )
        .with_rule(crate::autograd::Rule::Matmul(transpose, precision))
    }
}
