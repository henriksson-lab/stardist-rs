//! Analytic existing-dependency CPU witness, no dependency modification.
#[cfg(feature = "candle")]
fn main() -> candle_core::Result<()> {
    use candle_core::{Device, Tensor, Var};
    for values in [vec![1f32, 2., 3., 4.], vec![4f32; 4]] {
        let x = Var::from_tensor(&Tensor::from_vec(
            values.clone(),
            (1, 1, 2, 2),
            &Device::Cpu,
        )?)?;
        let result = x.as_tensor().max_pool2d((2, 2))?.sum_all()?;
        let grads = result.backward()?;
        let actual = grads
            .get(x.as_tensor())
            .ok_or_else(|| candle_core::Error::Msg("missing input gradient".into()))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        println!(
            "input={values:?} actual_vjp={actual:?} sum={}",
            actual.iter().sum::<f32>()
        );
    }
    Ok(())
}
#[cfg(not(feature = "candle"))]
fn main() {
    eprintln!("enable --features candle");
    std::process::exit(2);
}
