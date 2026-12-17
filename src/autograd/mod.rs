//! Reverse-mode automatic differentiation. A graph lives as long as its outputs.
//! Gradients accumulate on leaves between calls to `backward` and `zero_grad`.
pub mod functions;
mod higher;
pub(crate) use higher::Rule;
pub use higher::{grad_create_graph, hessian_vector_product};

use crate::{device::Storage, Tensor};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};

thread_local! { static TRACKING: Cell<bool> = const { Cell::new(true) }; }

pub fn is_grad_enabled() -> bool {
    TRACKING.get()
}

fn run<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            TRACKING.set(self.0);
        }
    }
    let _guard = Restore(TRACKING.replace(enabled));
    f()
}

/// Disable graph construction on this thread for the duration of the closure.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    run(false, f)
}

/// Re-enable graph construction within a `no_grad` closure.
pub fn with_grad<T>(f: impl FnOnce() -> T) -> T {
    run(true, f)
}

type Backward = dyn Fn(&Storage) -> Vec<Storage> + Send + Sync;

/// Keep value snapshots separate from graph identity. Replacing a parameter
/// after forward must not change the derivative of that forward pass.
pub(crate) struct Edge {
    pub tensor: Tensor,
    saved: Storage,
}

impl Edge {
    fn new(parent: &Tensor) -> Self {
        let mut tensor = parent.clone();
        tensor.requires_grad = parent.requires_grad();
        Self {
            tensor,
            saved: parent.raw_storage(),
        }
    }
}

pub(crate) struct Node {
    pub parents: Vec<Edge>,
    pub backward: Box<Backward>,
    pub rule: Rule,
}

impl Node {
    #[track_caller]
    pub fn record(
        parents: &[&Tensor],
        backward: impl Fn(&[f32]) -> Vec<Vec<f32>> + Send + Sync + 'static,
    ) -> Option<Self> {
        Self::native(parents, move |g| {
            backward(&g.host()).into_iter().map(Storage::from).collect()
        })
    }
    #[track_caller]
    pub fn native(
        parents: &[&Tensor],
        backward: impl Fn(&Storage) -> Vec<Storage> + Send + Sync + 'static,
    ) -> Option<Self> {
        let source = std::panic::Location::caller();
        (is_grad_enabled() && parents.iter().any(|t| t.requires_grad())).then(|| Self {
            parents: parents.iter().map(|t| Edge::new(t)).collect(),
            backward: Box::new(backward),
            rule: Rule::Unsupported(source),
        })
    }
}

pub(crate) fn accumulate(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (a, b) in dst.iter_mut().zip(src) {
        *a += b;
    }
}

/// Compute first-order vector-Jacobian products without touching any .grad()
/// buffers. Inputs may include intermediate nodes. An unused input returns None.
pub fn grad(
    output: &Tensor,
    inputs: &[&Tensor],
    grad_output: Option<&Tensor>,
) -> Vec<Option<Tensor>> {
    let seed = if let Some(g) = grad_output {
        assert_eq!(output.shape(), g.shape(), "gradient shape mismatch");
        g.logical_storage()
    } else {
        assert_eq!(output.numel, 1, "non-scalar outputs need grad_output");
        vec![1.].into()
    };
    let mut values: HashMap<_, _> = inputs
        .iter()
        .map(|t| {
            assert!(t.requires_grad(), "input does not track gradients");
            (t.id(), None)
        })
        .collect();
    traverse(output, seed, |t, g| {
        if let Some(slot) = values.get_mut(&t.id()) {
            *slot = Some(Tensor::from_storage(g, t.shape(), None));
        }
    });
    inputs.iter().map(|t| values[&t.id()].clone()).collect()
}

pub(crate) fn backward(root: &Tensor, seed: Storage) {
    traverse(root, seed, |t, g| {
        if t.is_leaf() || t.retains_grad() {
            t.accumulate_grad(g);
        }
    });
}

fn traverse(root: &Tensor, seed: Storage, mut visit: impl FnMut(&Tensor, Storage)) {
    assert!(
        root.requires_grad(),
        "backward requires a tensor that tracks gradients"
    );
    let order = postorder(root);
    let mut pending = HashMap::from([(root.id(), seed.on(root.device_type()).unwrap())]);
    for t in order.into_iter().rev() {
        let grad = pending.remove(&t.id()).expect("missing upstream gradient");
        if let Some(node) = &t.node {
            let grads = (node.backward)(&grad);
            assert_eq!(
                grads.len(),
                node.parents.len(),
                "wrong number of input gradients"
            );
            for (edge, g) in node.parents.iter().zip(grads) {
                let parent = &edge.tensor;
                if !parent.requires_grad {
                    continue;
                }
                assert_eq!(g.len(), parent.numel, "wrong input gradient size");
                let g = g.on(parent.device_type()).unwrap();
                pending
                    .entry(parent.id())
                    .and_modify(|sum| sum.accumulate(&g))
                    .or_insert(g);
            }
        }
        visit(t, grad);
    }
}

fn postorder(root: &Tensor) -> Vec<&Tensor> {
    // Iterative postorder handles deep graphs and repeated edges such as x * x.
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![(root, false)];
    while let Some((t, expanded)) = stack.pop() {
        if expanded {
            order.push(t);
        } else if visited.insert(t.id()) {
            stack.push((t, true));
            if let Some(node) = &t.node {
                stack.extend(
                    node.parents
                        .iter()
                        .filter(|p| p.tensor.requires_grad)
                        .map(|p| (&p.tensor, false)),
                );
            }
        }
    }

    order
}
