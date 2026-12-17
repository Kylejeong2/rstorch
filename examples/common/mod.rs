use rstorch::Device;

pub fn device() -> Result<Device, String> {
    let device: Device = std::env::var("RSTORCH_DEVICE")
        .unwrap_or_else(|_| "cpu".to_owned())
        .parse()?;
    device.check()?;
    eprintln!("Training on {device}");
    Ok(device)
}
