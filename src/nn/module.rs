use super::checkpoint;
use crate::{Device, Tensor};
use std::collections::{BTreeMap, HashMap};
use std::{fmt, io};

pub trait Parameter {
    fn zero_grad(&mut self);
    fn requires_grad(&self) -> bool;
    fn set_requires_grad(&mut self, requires_grad: bool);
    fn to_device(&mut self, device: &str);
    fn shape(&self) -> &[usize];
    fn data(&self) -> &Tensor;
    fn data_mut(&mut self) -> &mut Tensor;
    fn set_data(&mut self, data: Vec<f32>) -> Result<(), String>;
}

/// A trainable layer or composition of layers.
///
/// Training mode controls stateful behavior such as dropout. It is independent
/// of gradient tracking. Containers should propagate it to their children.
pub trait Module: fmt::Display {
    fn forward(&self, inputs: &[&Tensor]) -> Result<Tensor, String>;

    fn call(&self, inputs: &[&Tensor]) -> Result<Tensor, String> {
        self.forward(inputs)
    }

    fn apply(&self, input: &Tensor) -> Result<Tensor, String> {
        self.forward(&[input])
    }

    fn is_training(&self) -> bool;
    fn set_training(&mut self, training: bool);

    fn train(&mut self) {
        self.set_training(true);
    }

    fn eval(&mut self) {
        self.set_training(false);
    }

    fn modules(&self) -> Vec<&dyn Module> {
        Vec::new()
    }

    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        Vec::new()
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        self.modules()
            .into_iter()
            .flat_map(|m| m.parameters())
            .collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        self.modules_mut()
            .into_iter()
            .flat_map(|m| m.parameters_mut())
            .collect()
    }

    /// Names used by SafeTensors checkpoints. Override for custom layer names.
    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        self.parameters()
            .into_iter()
            .enumerate()
            .map(|(i, p)| (format!("param{i}"), p))
            .collect()
    }

    /// Persistent, non-trainable state such as normalization running statistics.
    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        Vec::new()
    }

    fn zero_grad(&mut self) {
        for param in self.parameters_mut() {
            param.zero_grad();
        }
    }

    /// Mutable counterpart to named_buffers for device transfers.
    fn buffers_mut(&mut self) -> Vec<&mut Tensor> {
        self.modules_mut()
            .into_iter()
            .flat_map(|m| m.buffers_mut())
            .collect()
    }

    /// Transfer registered parameters and buffers before creating the optimizer.
    /// Finish all fallible transfers before replacing any handles.
    fn to(&mut self, device: Device) -> Result<(), String> {
        device.check()?;
        let mut moved = HashMap::new();
        for t in self
            .parameters()
            .into_iter()
            .map(|p| p.data())
            .chain(self.named_buffers().into_iter().map(|(_, t)| t))
        {
            if t.device_type() != device && !moved.contains_key(&t.id()) {
                moved.insert(t.id(), t.moved_leaf(device)?);
            }
        }
        for p in self.parameters_mut() {
            if let Some(t) = moved.get(&p.data().id()) {
                *p.data_mut() = t.clone();
            }
        }
        for buffer in self.buffers_mut() {
            if let Some(t) = moved.get(&buffer.id()) {
                *buffer = t.clone();
            }
        }
        Ok(())
    }

    fn to_device(&mut self, device: &str) {
        self.to(device.parse().expect("invalid device"))
            .expect("model transfer failed");
    }

    /// Preserve the original positional JSON keys. For exact tensor shapes and
    /// PyTorch-compatible names, use a file with the `.safetensors` extension.
    fn state_dict(&self) -> HashMap<String, Vec<f32>> {
        self.parameters()
            .into_iter()
            .enumerate()
            .map(|(i, p)| (format!("param{i}"), p.data().to_vec()))
            .chain(
                self.named_buffers()
                    .into_iter()
                    .map(|(name, t)| (name, t.to_vec())),
            )
            .collect()
    }

    /// Check all names and sizes before changing any data. Parameter handles
    /// held by an existing optimizer continue to refer to these same tensors.
    fn load_state_dict(&mut self, state: &HashMap<String, Vec<f32>>) -> Result<(), String> {
        let tensors = self
            .parameters()
            .into_iter()
            .enumerate()
            .map(|(i, p)| (format!("param{i}"), p.data()))
            .chain(self.named_buffers())
            .collect::<Vec<_>>();
        if state.len() != tensors.len() {
            return Err(format!(
                "expected {} tensors, found {}",
                tensors.len(),
                state.len()
            ));
        }
        for (name, tensor) in &tensors {
            if !tensor.is_leaf() {
                return Err(format!("cannot load into non-leaf tensor {name}"));
            }
            let values = state
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            if values.len() != tensor.numel {
                return Err(format!(
                    "expected {} values for {name}, found {}",
                    tensor.numel,
                    values.len()
                ));
            }
        }
        let updates = tensors
            .iter()
            .map(|(name, tensor)| tensor.prepare_update(state[name].clone().into()))
            .collect::<Result<Vec<_>, _>>()?;
        for update in updates {
            update();
        }
        Ok(())
    }

    /// Save parameters and persistent buffers as SafeTensors or legacy JSON.
    fn save(&self, filename: &str) -> io::Result<()> {
        if filename.ends_with(".safetensors") {
            checkpoint::save(self, filename)
        } else {
            let state = self.state_dict();
            if state.values().flatten().any(|value| !value.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "JSON cannot encode non-finite weights",
                ));
            }
            std::fs::write(filename, serde_json::to_vec(&state)?)
        }
    }

    /// Load a checkpoint into the existing model, requiring an exact key match.
    fn load(&mut self, filename: &str) -> io::Result<()> {
        let bytes = std::fs::read(filename)?;
        if filename.ends_with(".safetensors") {
            checkpoint::load(self, &bytes)
        } else {
            self.load_state_dict(&serde_json::from_slice(&bytes)?)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        }
    }

    fn module_name(&self) -> &'static str {
        std::any::type_name::<Self>()
            .split("::")
            .last()
            .unwrap_or("Module")
    }

    fn inner_repr(&self) -> String {
        String::new()
    }
}

/// Registration helper for custom modules. Traversal is lexicographic, with
/// the module's own parameters preceding those of its children.
pub struct ModuleBase {
    training: bool,
    modules: BTreeMap<String, Box<dyn Module>>,
    parameters: BTreeMap<String, Box<dyn Parameter>>,
}

impl ModuleBase {
    pub fn new() -> Self {
        Self {
            training: true,
            modules: BTreeMap::new(),
            parameters: BTreeMap::new(),
        }
    }

    pub fn add_module(&mut self, name: String, mut module: Box<dyn Module>) {
        assert!(!name.is_empty() && !name.contains('.') && !self.parameters.contains_key(&name));
        module.set_training(self.training);
        self.modules.insert(name, module);
    }

    pub fn add_parameter(&mut self, name: String, parameter: Box<dyn Parameter>) {
        assert!(!name.is_empty() && !name.contains('.') && !self.modules.contains_key(&name));
        self.parameters.insert(name, parameter);
    }
}

impl Default for ModuleBase {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for ModuleBase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.module_name())?;
        for (key, module) in &self.modules {
            write!(f, "\n   ({key}): {module}")?;
        }
        write!(f, "\n)")
    }
}

impl Module for ModuleBase {
    fn forward(&self, _inputs: &[&Tensor]) -> Result<Tensor, String> {
        Err("ModuleBase only registers parameters and child modules".to_string())
    }

    fn parameters(&self) -> Vec<&dyn Parameter> {
        let mut params: Vec<&dyn Parameter> = self.parameters.values().map(Box::as_ref).collect();
        for module in self.modules.values() {
            params.extend(module.parameters());
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut dyn Parameter> {
        let mut params: Vec<&mut dyn Parameter> = Vec::new();
        for param in self.parameters.values_mut() {
            params.push(param.as_mut());
        }
        for module in self.modules.values_mut() {
            params.extend(module.parameters_mut());
        }
        params
    }

    fn named_parameters(&self) -> Vec<(String, &dyn Parameter)> {
        let mut params: Vec<_> = self
            .parameters
            .iter()
            .map(|(name, p)| (name.clone(), p.as_ref()))
            .collect();
        for (name, module) in &self.modules {
            params.extend(
                module
                    .named_parameters()
                    .into_iter()
                    .map(|(key, p)| (format!("{name}.{key}"), p)),
            );
        }
        params
    }

    fn named_buffers(&self) -> Vec<(String, &Tensor)> {
        self.modules
            .iter()
            .flat_map(|(name, module)| {
                module
                    .named_buffers()
                    .into_iter()
                    .map(move |(key, t)| (format!("{name}.{key}"), t))
            })
            .collect()
    }

    fn modules(&self) -> Vec<&dyn Module> {
        self.modules.values().map(Box::as_ref).collect()
    }

    fn modules_mut(&mut self) -> Vec<&mut dyn Module> {
        let mut modules: Vec<&mut dyn Module> = Vec::with_capacity(self.modules.len());
        for module in self.modules.values_mut() {
            modules.push(module.as_mut());
        }
        modules
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        for module in self.modules.values_mut() {
            module.set_training(training);
        }
    }
}
