//! Test-only worker for scripts/upstream.py. Each JSON header is followed by
//! dense little-endian f32 tensors, preserving signed zeros, infinities and NaNs.
use rstorch::{autograd, linalg, Device, Tensor};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Read, Write};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Request {
    op: String,
    shapes: Vec<Vec<usize>>,
    backward: bool,
    dims: Vec<i32>,
    shape: Vec<isize>,
    indices: Vec<usize>,
    keepdim: bool,
    correction: f32,
    alpha: Option<f32>,
    beta: f32,
    threshold: f32,
    approximate: bool,
    upper: bool,
}

impl Request {
    // Fold a tuple of axes into one contiguous lane using rstorch view ops.
    // The same graph is differentiated for the upstream variant tests.
    fn reduce(&self, x: &Tensor) -> Tensor {
        let (input, dim, restore) = if self.dims.len() == 1 {
            (x.clone(), self.dims[0], None)
        } else {
            let reduced = |i: usize| self.dims.is_empty() || self.dims.contains(&(i as i32));
            let mut order: Vec<_> = (0..x.ndim).collect();
            order.sort_by_key(|&i| reduced(i));
            let mut shape = Vec::new();
            let mut output_shape = Vec::new();
            let mut width = 1;
            for (i, &n) in x.shape().iter().enumerate() {
                if reduced(i) {
                    width *= n;
                    if self.keepdim {
                        output_shape.push(1);
                    }
                } else {
                    shape.push(n);
                    output_shape.push(n);
                }
            }
            shape.push(width);
            (x.permute(&order).reshape(&shape), -1, Some(output_shape))
        };
        let keep = self.keepdim;
        let out = match self.op.as_str() {
            "mean" => input.mean_dim(dim, keep),
            "sum" => input.sum_dim(dim, keep),
            "prod" => input.prod_dim(dim, keep),
            "amax" => input.max_dim(dim, keep).0,
            "amin" => input.min_dim(dim, keep).0,
            "logsumexp" => input.logsumexp(dim, keep),
            "std" => input.std_with_correction(dim, self.correction, keep),
            "var" => input.var_with_correction(dim, self.correction, keep),
            _ => unreachable!(),
        };
        match restore {
            Some(shape) => out.reshape(&shape),
            None => out,
        }
    }

    fn apply(&self, xs: &[Tensor]) -> Result<Tensor, String> {
        let x = &xs[0];
        let dim = || self.dims[0];
        let shape = || self.shape.iter().map(|&v| v as usize).collect::<Vec<_>>();
        let scaled_rhs = || self.alpha.map_or_else(|| xs[1].clone(), |a| &xs[1] * a);
        Ok(match self.op.as_str() {
            "abs" => x.abs(),
            "cos" => x.cos(),
            "erf" => x.erf(),
            "exp" => x.exp(),
            "log" => x.log(),
            "log1p" => x.log1p(),
            "neg" => -x,
            "reciprocal" => x.reciprocal(),
            "rsqrt" => x.rsqrt(),
            "sigmoid" => x.sigmoid(),
            "sin" => x.sin(),
            "sqrt" => x.sqrt(),
            "square" => x.square(),
            "tanh" => x.tanh(),
            "nn.functional.relu" => x.relu(),
            "nn.functional.leaky_relu" => x.leaky_relu(self.alpha.unwrap_or(0.01)),
            "nn.functional.silu" => x.silu(),
            "nn.functional.softplus" => x.softplus_with(self.beta, self.threshold),
            "nn.functional.gelu" if self.approximate => x.gelu_tanh(),
            "nn.functional.gelu" => x.gelu(),
            "nn.functional.linear" => x.linear(&xs[1], xs.get(2)),
            "add" => x + scaled_rhs(),
            "sub" => x - scaled_rhs(),
            "mul" => x * &xs[1],
            "div" => x / &xs[1],
            "pow" => x.pow_tensor(&xs[1]),
            "mm" | "bmm" | "dot" | "mv" | "matmul" => x.matmul(&xs[1]),
            "linalg.det" => linalg::batched_det(x)?,
            "linalg.inv" => linalg::batched_inv(x)?,
            "linalg.solve" => linalg::batched_solve(x, &xs[1])?,
            "linalg.cholesky" => {
                if self.upper {
                    linalg::batched_cholesky(&x.transpose_dims(-2, -1))?.transpose_dims(-2, -1)
                } else {
                    linalg::batched_cholesky(x)?
                }
            }
            "reshape" => x.view(&self.shape),
            "expand" => x.expand(&shape()),
            "flatten" => x.flatten(dim(), self.dims[1]),
            "permute" => x.permute(&shape()),
            "transpose" => x.transpose_dims(dim(), self.dims[1]),
            "t" if x.ndim == 2 => x.transpose(),
            "t" => x.clone(),
            "unsqueeze" => x.unsqueeze(dim()),
            "squeeze" if self.dims.is_empty() => x.squeeze(),
            "squeeze" => x.squeeze_dim(dim()),
            "narrow" => x.narrow(dim(), self.indices[0], self.indices[1]),
            "select" => x.narrow(dim(), self.indices[0], 1).squeeze_dim(dim()),
            "index_select" => x.index_select(dim(), &self.indices),
            "gather" => x.gather(dim(), &self.indices, &shape()),
            "stack" => Tensor::stack(&xs.iter().collect::<Vec<_>>(), dim()),
            "cat" => Tensor::cat(&xs.iter().collect::<Vec<_>>(), dim()),
            "cumsum" => x.cumsum(dim()),
            "softmax" => x.softmax(dim()),
            "log_softmax" => x.log_softmax(dim()),
            "mean" | "sum" | "prod" | "std" | "var" | "amax" | "amin" | "logsumexp" => {
                self.reduce(x)
            }
            _ => return Err(format!("unknown operation {}", self.op)),
        })
    }

    fn run(&self, mut inputs: Vec<Tensor>) -> Result<Vec<Tensor>, String> {
        if !self.backward {
            return Ok(vec![self.apply(&inputs)?]);
        }
        let seed = inputs.pop().ok_or("missing upstream gradient")?;
        for x in &mut inputs {
            x.set_requires_grad(true);
        }
        let output = self.apply(&inputs)?;
        let operands: Vec<_> = inputs.iter().collect();
        autograd::grad(&output, &operands, Some(&seed))
            .into_iter()
            .map(|g| g.ok_or_else(|| "missing input gradient".to_string()))
            .collect()
    }
}

fn read_tensor(input: &mut impl Read, shape: &[usize], device: Device) -> Result<Tensor, String> {
    let n = shape
        .iter()
        .try_fold(4usize, |n, &s| n.checked_mul(s))
        .ok_or("invalid shape")?;
    let mut bytes = vec![0u8; n];
    input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Tensor::from_vec(values, shape)?.to(device)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device: Device = std::env::args().nth(1).unwrap_or("cpu".into()).parse()?;
    if !device.is_available() {
        return Err(format!("unavailable device {device:?}").into());
    }
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut header = String::new();
    while input.read_line(&mut header)? != 0 {
        let request: Request = serde_json::from_str(&header)?;
        header.clear();
        let inputs = request
            .shapes
            .iter()
            .map(|s| read_tensor(&mut input, s, device))
            .collect::<Result<_, _>>()?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| request.run(inputs)))
            .unwrap_or_else(|_| Err(format!("{} panicked", request.op)));
        match result {
            Ok(tensors) => {
                let shapes: Vec<_> = tensors.iter().map(Tensor::shape).collect();
                writeln!(output, "{}", json!({"shapes": shapes}))?;
                for t in tensors {
                    for &x in t.data().iter() {
                        output.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            Err(message) => writeln!(output, "{}", json!({"error": message}))?,
        }
        output.flush()?;
    }
    Ok(())
}
