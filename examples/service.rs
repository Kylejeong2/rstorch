//! Run a model behind a bounded synchronous inference API. To load your
//! own two-input linear layer, pass its SafeTensors checkpoint as argv[1].
use rstorch::{
    inference::{Session, SessionConfig},
    nn::{checkpoint, Linear, Parameter},
    Device,
};
use std::{error::Error, io::Read, path::PathBuf, sync::Arc};

fn main() -> Result<(), Box<dyn Error>> {
    let mut config = SessionConfig::new(&[2], &[1], 32, 4);
    config.device = std::env::var("RSTORCH_DEVICE")
        .unwrap_or_else(|_| "cpu".to_owned())
        .parse::<Device>()?;
    let baseline = Linear::new(2, 1, false);
    baseline.weight.data().set_data(vec![2., 1.])?;
    let session = Arc::new(Session::new(baseline, config)?);
    let example = [1., 3., 4., 2.];
    assert_eq!(session.predict(&example)?, [5., 10.]);

    // Bound reads even if the file changes between opening and reading.
    let candidate = if let Some(path) = std::env::args_os().nth(1).map(PathBuf::from) {
        const MAX_BYTES: u64 = 64 * 1024;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_BYTES as usize {
            return Err("oversized checkpoint".into());
        }
        let mut model = Linear::new(2, 1, false);
        checkpoint::load_bytes(&mut model, &bytes, true)?;
        model
    } else {
        let model = Linear::new(2, 1, false);
        model.weight.data().set_data(vec![1., -1.])?;
        model
    };
    session.reload(candidate)?;
    let handler = Arc::clone(&session);
    let prediction = std::thread::spawn(move || handler.predict(&example))
        .join()
        .map_err(|_| "inference thread failed")??;
    println!("{prediction:?}");
    Ok(())
}
