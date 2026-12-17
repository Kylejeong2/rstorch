//! Device-resident forward and reverse operations. Irregular layouts and
//! unsupported primitives take the host path in their usual implementations.
use super::{Node, Tensor};
use crate::device::{Gemm, Op, Storage};

impl Tensor {
    pub(super) fn gpu_unary(&self, op: Op, scalar: f32) -> Self {
        use Op::*;
        let x = self.logical_storage();
        let y = x.scalar(op, scalar);
        let saved = y.clone();
        let node = Node::native(&[self], move |g| {
            let y = &saved;
            let dx = match op {
                Add => g.clone(),
                Mul | Div => g.scalar(op, scalar),
                ReverseDiv => y.binary(&x, Div).binary(g, Mul).scalar(Mul, -1.),
                Relu => x.binary(g, ReluGrad),
                Silu => x.binary(g, SiluGrad),
                Gelu => x.binary(g, GeluGrad),
                Tanh => g
                    .binary(&y.binary(y, Mul), Mul)
                    .scalar(Mul, -1.)
                    .binary(g, Add),
                Sigmoid => g
                    .binary(y, Mul)
                    .binary(&y.scalar(Mul, -1.).scalar(Add, 1.), Mul),
                Exp => g.binary(y, Mul),
                Log => g.binary(&x, Div),
                Sqrt => g.binary(y, Div).scalar(Mul, 0.5),
                Abs => g.binary(&x.scalar(Sign, 0.), Mul),
                Sin => g.binary(&x.scalar(Cos, 0.), Mul),
                Cos => g.binary(&x.scalar(Sin, 0.), Mul).scalar(Mul, -1.),
                _ => unreachable!("invalid unary op"),
            };
            vec![dx]
        });
        Self::from_storage(y, self.shape(), node)
    }

    pub(super) fn gpu_binary(&self, rhs: &Self, op: Op) -> Option<Self> {
        use Op::*;
        if self.numel == 0 || rhs.numel == 0 {
            return None;
        }
        if !self.shape().ends_with(rhs.shape()) {
            return if rhs.shape().ends_with(self.shape()) && matches!(op, Add | Mul) {
                rhs.gpu_binary(self, op)
            } else {
                None
            };
        }
        Self::same_device(&[self, rhs]);
        let (x, y) = (self.logical_storage(), rhs.logical_storage());
        let out = x.binary(&y, op);
        let (gx, gy) = (self.requires_grad(), rhs.requires_grad());
        let node = Node::native(&[self, rhs], move |g| {
            let dx = if !gx {
                Vec::new().into()
            } else {
                match op {
                    Add | Sub => g.clone(),
                    Mul | Div => g.binary(&y, op),
                    _ => unreachable!(),
                }
            };
            let dy = if !gy {
                Vec::new().into()
            } else {
                let v = match op {
                    Add => g.clone(),
                    Sub => g.scalar(Mul, -1.),
                    Mul => g.binary(&x, Mul),
                    Div => x
                        .binary(&y, Div)
                        .binary(&y, Div)
                        .binary(g, Mul)
                        .scalar(Mul, -1.),
                    _ => unreachable!(),
                };
                if y.len() == x.len() {
                    v
                } else {
                    v.sum(1, x.len() / y.len(), y.len())
                }
            };
            vec![dx, dy]
        });
        Some(Self::from_storage(out, self.shape(), node))
    }

    pub(super) fn gpu_reduce(
        &self,
        shape: &[usize],
        outer: usize,
        width: usize,
        inner: usize,
        scale: f32,
    ) -> Self {
        let x = self.logical_storage();
        let mut out = x.sum(outer, width, inner);
        if scale != 1. {
            out = out.scalar(Op::Mul, scale);
        }
        let node = Node::native(&[self], move |grad| {
            let expanded = x.map(Some(grad), Op::Expand, inner as f32);
            vec![if scale == 1. {
                expanded
            } else {
                expanded.scalar(Op::Mul, scale)
            }]
        });
        Self::from_storage(out, shape, node)
    }

    pub(super) fn gpu_softmax(&self, width: usize, log: bool) -> Self {
        let out = self.logical_storage().softmax(width, log);
        let saved = out.clone();
        let node = Node::native(&[self], move |grad| {
            vec![saved.softmax_backward(grad, width, log)]
        });
        Self::from_storage(out, self.shape(), node)
    }

    pub(super) fn gpu_product(
        &self,
        rhs: &Self,
        transpose: bool,
        bias: Option<&Self>,
        shape: &[usize],
        spec: Gemm,
    ) -> Self {
        let Gemm {
            m,
            k,
            n,
            batch,
            trans_a,
            trans_b,
            broadcast_a,
            broadcast_b,
        } = spec;
        let parents = [self, rhs, bias.unwrap_or(rhs)];
        let parents = &parents[..2 + usize::from(bias.is_some())];
        Self::same_device(parents);
        let a = if trans_a {
            self.raw_storage()
        } else {
            self.logical_storage()
        };
        let b = if trans_b ^ transpose {
            rhs.raw_storage()
        } else {
            rhs.logical_storage()
        };
        let precision = crate::amp::current_precision();
        let product = move |a: &Storage, b: &Storage, spec| a.matmul(b, spec, precision);
        let mut out = product(&a, &b, spec);
        if let Some(bias) = bias {
            out = out.binary(&bias.logical_storage(), Op::Add);
        }
        let (ga, gb, gc) = (
            self.requires_grad(),
            rhs.requires_grad(),
            bias.map(Self::requires_grad),
        );
        let node = Node::native(parents, move |g| {
            // dA = G Bᵀ and dB = Aᵀ G. A transposed weight expects dBᵀ.
            let reduce = |v: Storage, broadcast: bool| {
                if broadcast {
                    v.sum(1, batch, v.len() / batch)
                } else {
                    v
                }
            };
            let da = if ga {
                let v = product(
                    g,
                    &b,
                    Gemm {
                        m,
                        k: n,
                        n: k,
                        batch,
                        trans_a: false,
                        trans_b: !trans_b,
                        broadcast_a: false,
                        broadcast_b,
                    },
                );
                reduce(v, broadcast_a)
            } else {
                Vec::new().into()
            };
            let db = if gb {
                let v = if transpose {
                    product(
                        g,
                        &a,
                        Gemm {
                            m: n,
                            k: m,
                            n: k,
                            batch,
                            trans_a: true,
                            trans_b: trans_a,
                            broadcast_a: false,
                            broadcast_b: broadcast_a,
                        },
                    )
                } else {
                    product(
                        &a,
                        g,
                        Gemm {
                            m: k,
                            k: m,
                            n,
                            batch,
                            trans_a: !trans_a,
                            trans_b: false,
                            broadcast_a,
                            broadcast_b: false,
                        },
                    )
                };
                reduce(v, broadcast_b)
            } else {
                Vec::new().into()
            };
            let mut grads = vec![da, db];
            if let Some(required) = gc {
                grads.push(if required {
                    g.sum(1, batch * m, n)
                } else {
                    Vec::new().into()
                });
            }
            grads
        });
        Self::from_storage(out, shape, node)
            .with_rule(crate::autograd::Rule::Matmul(transpose, precision))
    }
}
