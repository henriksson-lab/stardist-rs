#![cfg(feature = "candle")]
use candle_core::{Device, Tensor};
use stardist_rs::{Config2D, model::candle::StarDist2D};
#[test]
fn zero_loader_destination_preserves_predictions_and_reports_all_stages() -> candle_core::Result<()>
{
    let config = Config2D::from_json_file("assets/models/examples/2D_demo/config.json").unwrap();
    let model = StarDist2D::try_init(config, &Device::Cpu).unwrap();
    let input = Tensor::zeros((1, 1, 32, 32), candle_core::DType::F32, &Device::Cpu)?;
    let original = model.forward(&input)?;
    let stages = model.forward_spatial_features(&input)?;
    assert_eq!(stages.len(), 9);
    assert_eq!(stages[0].values.dims(), [1, 32, 32, 32]);
    assert_eq!(stages[8].values.dims(), [1, 128, 16, 16]);
    assert!(
        original
            .prob
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| *v == 0.5)
    );
    assert!(
        original
            .dist
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| *v == 0.)
    );
    assert_eq!(stages[0].geometry.stride_yx, [1; 2]);
    assert_eq!(stages[0].geometry.first_center_yx, [0.; 2]);
    assert_eq!(stages[8].geometry.stride_yx, [2; 2]);
    assert_eq!(stages[8].geometry.first_center_yx, [0.5; 2]);
    assert_eq!(
        stages[8].geometry.receptive_field_spans_by_phase_yx[0],
        vec![
            [-94, 93],
            [-94, 109],
            [-94, 109],
            [-94, 109],
            [-94, 109],
            [-94, 109],
            [-94, 109],
            [-78, 109]
        ]
    );
    Ok(())
}
