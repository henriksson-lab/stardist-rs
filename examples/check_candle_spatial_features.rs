//! CPU-only loaded-checkpoint feature/parity checks. No optimizer or downloads.
#[cfg(all(feature = "candle", feature = "hdf5"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use candle_core::{Device, Tensor, Var};
    use std::{env, fs::OpenOptions, io::Write, path::Path};
    let a: Vec<_> = env::args().collect();
    if a.len() != 4 {
        return Err(
            "usage: check_candle_spatial_features MODEL_DIR PRE_API_BASELINE_JSON FRESH_REPORT"
                .into(),
        );
    }
    let model_dir = Path::new(&a[1]);
    let config = stardist_rs::Config2D::from_json_file(model_dir.join("config.json"))?;
    let weights = stardist_rs::weights::load_keras_hdf5_weights(model_dir.join("weights_best.h5"))?;
    assert_eq!(weights.tensors.len(), 38);
    assert!(
        weights
            .tensors
            .values()
            .all(|v| v.values.iter().all(|x| x.is_finite()))
    );
    let model = stardist_rs::model::candle::StarDist2D::try_init(config.clone(), &Device::Cpu)?
        .load_keras_weights(&weights, &Device::Cpu)?;
    // Existing loader must reject missing keys and incompatible kernel shapes.
    let mut missing = weights.clone();
    missing.tensors.remove("conv2d_1/conv2d_1/kernel:0");
    assert!(
        stardist_rs::model::candle::StarDist2D::try_init(config.clone(), &Device::Cpu)?
            .load_keras_weights(&missing, &Device::Cpu)
            .is_err()
    );
    let mut wrong = weights.clone();
    wrong
        .tensors
        .get_mut("conv2d_1/conv2d_1/kernel:0")
        .ok_or("missing kernel")?
        .shape[0] += 1;
    assert!(
        stardist_rs::model::candle::StarDist2D::try_init(config, &Device::Cpu)?
            .load_keras_weights(&wrong, &Device::Cpu)
            .is_err()
    );
    let values: Vec<f32> = (0..64 * 64)
        .map(|i| ((i * 17) % 257) as f32 / 256.)
        .collect();
    let input = Tensor::from_vec(values, (1, 1, 64, 64), &Device::Cpu)?;
    let out = model.forward(&input)?;
    let prob = out.prob.flatten_all()?.to_vec1::<f32>()?;
    let dist = out.dist.flatten_all()?.to_vec1::<f32>()?;
    let baseline: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    for (name, actual) in [("prob", &prob), ("dist", &dist)] {
        let old: Vec<f32> = baseline[name]
            .as_array()
            .ok_or("missing baseline array")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|value| value as f32)
                    .ok_or("expected numeric baseline")
            })
            .collect::<Result<_, _>>()?;
        assert_eq!(&old, actual, "pre-API {name} exact parity");
    }
    let features = model.forward_spatial_features(&input)?;
    assert_eq!(features.len(), 9);
    let expected = [
        ("pre_pool_0", 32, 1, 0.),
        ("encoder_0", 32, 2, 0.5),
        ("encoder_1", 64, 4, 1.5),
        ("encoder_2", 128, 8, 3.5),
        ("middle", 128, 16, 7.5),
        ("decoder_0", 64, 8, 3.5),
        ("decoder_1", 32, 4, 1.5),
        ("decoder_2", 32, 2, 0.5),
        ("features", 128, 2, 0.5),
    ];
    let mut records = Vec::new();
    for (f, (name, c, stride, offset)) in features.iter().zip(expected) {
        assert_eq!(f.name, name);
        assert_eq!(f.values.dims(), [1, c, 64 / stride, 64 / stride]);
        assert_eq!(f.geometry.stride_yx, [stride; 2]);
        assert_eq!(f.geometry.first_center_yx, [offset; 2]);
        assert!(
            f.values
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|x| x.is_finite())
        );
        records.push(
            serde_json::json!({"name":f.name,"shape_ncyx":f.values.dims(),"geometry":f.geometry}),
        );
    }
    assert_eq!(
        features[0].geometry.receptive_field_spans_by_phase_yx[0],
        vec![[-2, 2]]
    );
    assert_eq!(
        features[4].geometry.receptive_field_spans_by_phase_yx[0],
        vec![[-62, 77]]
    );
    assert_eq!(
        features[8].geometry.receptive_field_spans_by_phase_yx[0],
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
    let last = &features.last().ok_or("missing spatial features")?.values;
    assert_eq!(
        candle_nn::ops::sigmoid(&model.prob.forward(last)?)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        prob
    );
    assert_eq!(
        model.dist.forward(last)?.flatten_all()?.to_vec1::<f32>()?,
        dist
    );
    let two = Tensor::cat(&[&input, &input], 0)?;
    let batch = model.forward_spatial_features(&two)?;
    for (one, two) in features.iter().zip(batch) {
        for b in 0..2 {
            assert_eq!(
                one.values.flatten_all()?.to_vec1::<f32>()?,
                two.values
                    .narrow(0, b, 1)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                "feature batch parity"
            );
        }
    }
    // Validate rather than assume that a source backward branch is numerically correct.
    let pool_input = Var::from_tensor(&Tensor::from_vec(
        vec![1f32, 2., 3., 4.],
        (1, 1, 2, 2),
        &Device::Cpu,
    )?)?;
    let pooled = pool_input.as_tensor().max_pool2d((2, 2))?.sum_all()?;
    let pool_grads = pooled.backward()?;
    let actual_pool_grad = pool_grads
        .get(pool_input.as_tensor())
        .ok_or("missing gradient")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let pool_correct = actual_pool_grad == vec![0., 0., 0., 1.];
    let input_var = Var::from_tensor(&input)?;
    let stage_graph = model.forward_spatial_features(input_var.as_tensor())?;
    let grads = stage_graph
        .last()
        .ok_or("missing spatial features")?
        .values
        .sqr()?
        .mean_all()?
        .backward()?;
    let input_grad = grads
        .get(input_var.as_tensor())
        .ok_or("missing gradient")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(input_grad.iter().all(|x| x.is_finite()) && input_grad.iter().any(|x| *x != 0.));
    let report = serde_json::json!({"schema":"stardist_spatial_feature_cpu_checks_v1","complete":true,"strict38required_shapes_loaded":true,
  "pre_api_prob_bit_exact":true,"pre_api_dist_bit_exact":true,"features_manual_heads_bit_exact":true,"batch2_features_bit_exact":true,
  "missing_and_wrong_shape_rejected":true,"stages":records,"feature_input_backward_exists_and_finite":true,
  "max_pool_unique_max_gradient":actual_pool_grad,"max_pool_gradient_correct":pool_correct,
  "trainability_qualification":"Existing Candle graph is retained, but finite backward is NOT correct training proof; unique-max analytic MaxPool VJP is separately reported. No optimizer/update or GPU.",
  "pretraining_qualification":"Local weights match tracked2019 upstream previously trained2D_demo, not microscopy foundation/pancreas validation."});
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&a[3])?;
    f.write_all(serde_json::to_string_pretty(&report)?.as_bytes())?;
    println!(
        "PASS spatial feature/parity checks; maxpool_gradient_correct={pool_correct}, actual={actual_pool_grad:?}"
    );
    Ok(())
}
#[cfg(not(all(feature = "candle", feature = "hdf5")))]
fn main() {
    eprintln!("enable --features candle,hdf5");
    std::process::exit(2);
}
