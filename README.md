# StarDist-rs

This is a Rust translation of [StarDist](https://github.com/stardist/stardist) - Object Detection with Star-convex Shapes

* 2027-01-02 — 0.2.0 tracks [StarDist e80c6de70069](https://github.com/stardist/stardist/commit/e80c6de70069). Fixed label matching and multiclass indexing, added checked model and archive handling, and reran the CPU and CUDA comparisons. See [upstream bugs](UPSTREAM_BUGS.md) and [deviations](DEVIATIONS.md).
* 2026-08-01: CI added
* 2026-07-30: Replaced clipper with faster pure rust version
* 2026-07-28: Speed now higher than original
* 2026-07-27: Work on getting proper speed. 2d is ok with GPU, and 3d CUDA now has exact-label parity with postprocessing close to the original implementation.
* 2026-07-26: Initial translation

Translated from upstream StarDist commit `e80c6de700693bc228ed3c9ba1dc19c3785667ee`.

Prediction is translated. Training is not: only its settings are prepared.

Note that this crate has non-Rust dependencies. The aim is to minimize them but it will take some time to get them to zero.

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Usage

CLI-style prediction adapters are kept behind the optional `cli` feature.

By default, `stardist-rs` enables Burn CPU inference and pure-Rust HDF5 weight loading. This is the recommended default when CPU inference is required. For GPU inference, enable the Candle GPU feature for your platform instead, such as `candle-cuda` or `candle-metal`.

```toml
[dependencies]
stardist-rs = { git = "https://github.com/henriksson-lab/stardist-rs.git" }
burn = { version = "0.23.0-pre.4", default-features = false, features = ["std", "train", "autodiff", "flex"] }
```

For Candle GPU inference instead:

```toml
[dependencies]
stardist-rs = { git = "https://github.com/henriksson-lab/stardist-rs.git", default-features = false, features = ["candle-cuda", "hdf5"] }
candle-core = "0.11"
```

To prefer Candle GPU when it is compiled in and available at runtime, while
falling back to Burn CPU otherwise, compile both backends and use
`preferred_inference_backend()`:

```toml
[dependencies]
stardist-rs = { git = "https://github.com/henriksson-lab/stardist-rs.git", features = ["candle-cuda"] }
```

```rust
match stardist_rs::preferred_inference_backend() {
    Some(stardist_rs::PreferredInferenceBackend::CandleCuda) => {
        // Use the Candle CUDA model path.
    }
    Some(stardist_rs::PreferredInferenceBackend::BurnCpu) => {
        // Use the Burn CPU model path.
    }
    _ => {
        // No compiled backend is available for this runtime.
    }
}
```

When upgrading to 0.2.0, handle the `Result` from Burn and Candle `init` before calling `load_keras_weights`. Keras kernel conversion and several ray and label helpers also return errors on invalid input. Code constructing `Block` literals must supply `predecessor_write_end`. Exhaustive matches on model build and axis divisibility errors need to handle `InvalidDimensions`. Direct prediction rejects multi-tile requests. Use the callback interface for custom tiling.

Cargo applies `[patch.crates-io]` only at the workspace root. To use the same Burn and Candle forks, copy the relevant patches from [Cargo.toml](Cargo.toml) to your root manifest.

Runnable examples are available under `examples/`:

```bash
cargo run --example config_thresholds
cargo run --example sample_data
cargo run --example bioimageio_helpers
```

### Compare against original Python StarDist

For local speed, peak-RSS, and parity checks on the bundled 2D real TIFF image,
generate an original Python StarDist artifact first, then run the Rust examples
against the same normalized tensor:

```bash
python3 scripts/bench_original_real_data.py 2d --out .tmp/bench_original_real_2d.npz
cargo run --release --features burn --example bench_burn_real_data -- 2d .tmp/bench_original_real_2d.npz
cargo run --release --features candle,hdf5 --example bench_candle_real_data -- 2d .tmp/bench_original_real_2d.npz cpu
```

To run and collect the 2D benchmark set in one JSON summary:

```bash
python3 scripts/bench_real_data.py --dimensions 2d --out .tmp/bench_real_data_summary.json
python3 scripts/bench_real_data.py --dimensions 2d --candle-cuda
CUDA_COMPUTE_CAP=75 python3 scripts/bench_real_data.py --dimensions 2d --candle-cuda --cuda-home /usr/local/cuda-12.8 --cuda-compute-cap 75
```

The Python script uses the untracked upstream checkout under `stardist/` and
writes timing/RSS JSON next to the NPZ. The Rust example loads the same input
and Python outputs, then reports Burn/Candle timing, peak RSS, and max/mean
absolute differences for raw predictions plus instance outputs. The benchmark
runner keeps the original Python baseline on CPU by default to avoid accidental
TensorFlow GPU failures; pass `--python-gpu` to benchmark original StarDist on
TensorFlow GPU. The
`--candle-cuda` runner option preflights for `nvcc`, then builds with
`--features candle-cuda,hdf5` only when the CUDA toolkit is available. Pass
`--cuda-home` to select a specific toolkit instead of the first `nvcc` on
`PATH`; pass `--cuda-compute-cap` if the benchmark environment cannot query the
driver directly.

Measured on 2027-01-02 on a Xeon Gold 6138 and Quadro RTX 5000 (sm75, CUDA 13.4, no cuDNN). Timings are indicative because the host was shared and compilation overlapped part of the run. These runs used Burn `8d15ad1d` and Candle `6d5141be` from the mahogny forks. The CUDA processes used temporary NVIDIA 620.70.06 libraries matching the loaded driver.

Python ran on CPU in every comparison, so CUDA rows also measure the change in hardware. Python raw inference is the mean of three runs. Rust raw inference and the other stages are single measurements. Totals add sparse prediction and postprocessing. Raw inference is already part of sparse prediction. Candle synchronizes the device before and after the raw forward pass. Peak RSS covers host memory only. Speed is Python time divided by Rust time, and RSS ratio is Rust divided by Python.

#### 2D demo on `assets/data/images/img2d.tif`

| Backend/device | Python raw inference | Rust raw inference | Raw speed | Python sparse predict | Rust sparse predict | Sparse speed | Python postprocess | Rust postprocess | Post speed | Python peak RSS | Rust peak RSS | RSS ratio | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Burn CPU | 0.301 s | 1.054 s | 0.29x | 0.176 s | 1.012 s | 0.17x | 1.077 s | 0.046 s | 23.29x | 1193.8 MiB | 124.3 MiB | 0.10x | Exact labels, max absolute errors 1.82e-06 (probability) and 3.81e-05 (distance) |
| Candle CPU | 0.301 s | 0.372 s | 0.81x | 0.176 s | 0.352 s | 0.50x | 1.077 s | 0.046 s | 23.31x | 1193.8 MiB | 288.0 MiB | 0.24x | Exact labels, max absolute errors 1.04e-06 (probability) and 2.29e-05 (distance) |
| Candle CUDA | 0.301 s | 0.067 s | 4.48x | 0.176 s | 0.091 s | 1.93x | 1.077 s | 0.046 s | 23.45x | 1193.8 MiB | 496.4 MiB | 0.42x | Exact labels, max absolute errors 2.00e-06 (probability) and 4.58e-05 (distance) |

| Backend/device | Python total | Rust total | Total speed |
| --- | ---: | ---: | ---: |
| Burn CPU | 1.254 s | 1.059 s | 1.18x |
| Candle CPU | 1.254 s | 0.398 s | 3.15x |
| Candle CUDA | 1.254 s | 0.137 s | 9.13x |

#### 3D demo on `assets/data/images/img3d.tif`

| Backend/device | Python raw inference | Rust raw inference | Raw speed | Python sparse predict | Rust sparse predict | Sparse speed | Python postprocess | Rust postprocess | Post speed | Python peak RSS | Rust peak RSS | RSS ratio | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Candle CUDA | 0.299 s | 0.120 s | 2.50x | 0.366 s | 0.179 s | 2.04x | 0.683 s | 0.465 s | 1.47x | 1316.4 MiB | 499.9 MiB | 0.38x | Exact labels, max absolute errors 7.15e-07 (probability) and 1.34e-05 (distance) |

| Backend/device | Python total | Rust total | Total speed |
| --- | ---: | ---: | ---: |
| Candle CUDA | 1.049 s | 0.644 s | 1.63x |

The 3D suppression step checks rendered overlap directly after the initial bounds checks. Python uses an additional Qhull filter. Label equality here applies to the demo volumes.

### Run the bundled 2D demo model with Burn

The Rust repository includes demo configs and thresholds under `assets/models/examples`. Obtain the corresponding `weights_best.h5` from the [upstream demo models](https://github.com/stardist/stardist/tree/e80c6de70069/models/examples) or provide compatible StarDist/Keras weights. Burn expects channels-first tensors, so a 2D grayscale image is shaped as `NCHW`.

```rust
use burn::tensor::Tensor;
use stardist_rs::{Config2D, model::burn as stardist_burn};
use stardist_rs::weights::load_keras_hdf5_weights;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Default::default();

    let config = Config2D::from_json_file("assets/models/examples/2D_demo/config.json")?;
    let weights = load_keras_hdf5_weights("path/to/weights_best.h5")?;

    let model = stardist_burn::StarDist2D::init(config, &device)?
        .load_keras_weights(&weights, &device)?;

    // Replace this with normalized image pixels in NCHW order.
    let image = Tensor::<4>::zeros([1, 1, 64, 64], &device);
    let outputs = model.forward(image);

    assert_eq!(outputs.prob.dims(), [1, 1, 32, 32]);
    assert_eq!(outputs.dist.dims(), [1, 32, 32, 32]);
    Ok(())
}
```

For 3D inference, use `Config3D`, `stardist_burn::StarDist3D`, the `3D_demo` files, and an `NCDHW` input tensor:

```rust
let config = stardist_rs::Config3D::from_json_file("assets/models/examples/3D_demo/config.json")?;
let weights = stardist_rs::weights::load_keras_hdf5_weights(
    "path/to/3d_weights_best.h5",
)?;
let model = stardist_rs::model::burn::StarDist3D::init(config, &device)?
    .load_keras_weights(&weights, &device)?;
let image = burn::tensor::Tensor::<5>::zeros([1, 1, 8, 16, 16], &device);
let outputs = model.forward(image);
```

### Run the bundled 2D demo model with Candle

Candle covers the 2D U-Net inference path. Use the `candle-cuda` or
`candle-metal` crate feature for local GPU builds; the Rust API stays the same
except for the selected `candle_core::Device`.

```rust
use candle_core::{Device, Tensor};
use stardist_rs::{Config2D, model::candle as stardist_candle};
use stardist_rs::weights::load_keras_hdf5_weights;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::Cpu;
    let config = Config2D::from_json_file("assets/models/examples/2D_demo/config.json")?;
    let weights = load_keras_hdf5_weights("path/to/weights_best.h5")?;

    let model = stardist_candle::StarDist2D::try_init(config, &device)?
        .load_keras_weights(&weights, &device)?;

    // Replace this with normalized image pixels in NCHW order.
    let image = Tensor::zeros((1, 1, 64, 64), candle_core::DType::F32, &device)?;
    let outputs = model.forward(&image)?;

    assert_eq!(outputs.prob.dims(), &[1, 1, 32, 32]);
    assert_eq!(outputs.dist.dims(), &[1, 32, 32, 32]);
    Ok(())
}
```

### Postprocess predictions without Burn

The geometry and non-maximum suppression utilities are plain Rust APIs. Use them when probability and radial-distance maps come from another inference runtime.

```rust
use stardist_rs::{non_maximum_suppression, polygons_to_label};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let shape = [3, 3];
    let n_rays = 4;
    let grid = [1, 1];

    let mut prob = vec![0.0; shape[0] * shape[1]];
    prob[4] = 0.95;

    // Distances are laid out as YX-ray for dense 2D predictions.
    let mut dist = vec![0.0; prob.len() * n_rays];
    dist[4 * n_rays..5 * n_rays].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);

    let nms = non_maximum_suppression(
        &dist,
        &prob,
        shape,
        n_rays,
        grid,
        None,
        0.4,
        0.5,
        true,
        true,
    )?;
    let labels = polygons_to_label(
        &nms.dist,
        &nms.points,
        shape,
        Some(&nms.prob),
        f32::NEG_INFINITY,
        [1.0, 1.0],
    )?;

    assert_eq!(labels.dim(), (3, 3));
    Ok(())
}
```

### BioImageIO helpers

The `bioimageio` module mirrors StarDist helper pieces such as metadata construction, the DeepImageJ postprocessing macro text, dependency environment generation, typed export metadata, and import of StarDist payload files from an extracted BioImageIO package. TensorFlow SavedModel execution/export and `bioimageio.core.build_model` remain explicit runtime boundaries because this crate does not embed TensorFlow or Python BioImageIO.

```rust
use stardist_rs::{
    export_bioimageio, BioimageioMode, BioimageioModelConfig, BioimageioThresholds,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let outdir = std::env::temp_dir().join("stardist-rs-bioimageio-readme");
    let model = BioimageioModelConfig {
        n_dim: 2,
        n_channel_in: 1,
        n_rays: 32,
        grid: vec![2, 2],
        axes_net: "YXC".to_string(),
        axes_out: "YXC".to_string(),
        axes_net_div_by: vec![16, 16, 1],
        is_multiclass: false,
        thresholds: BioimageioThresholds { prob: 0.5, nms: 0.4 },
        config_json: serde_json::json!({"n_dim": 2, "n_rays": 32}),
    };
    let export = export_bioimageio(
        &model,
        &outdir,
        &[0.0; 16],
        &[4, 4],
        Some("demo"),
        BioimageioMode::TensorflowSavedModelBundle,
        1.0,
        99.8,
        None,
        false,
    )?;

    println!("{}", export.zip_path.display());
    Ok(())
}
```





## License

BSD 3-Clause License

## How to cite

- Uwe Schmidt, Martin Weigert, Coleman Broaddus, and Gene Myers.
[*Cell Detection with Star-convex Polygons*](https://arxiv.org/abs/1806.03535).
International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI), Granada, Spain, September 2018.

- Martin Weigert, Uwe Schmidt, Robert Haase, Ko Sugawara, and Gene Myers.
[*Star-convex Polyhedra for 3D Object Detection and Segmentation in Microscopy*](http://openaccess.thecvf.com/content_WACV_2020/papers/Weigert_Star-convex_Polyhedra_for_3D_Object_Detection_and_Segmentation_in_Microscopy_WACV_2020_paper.pdf).
The IEEE Winter Conference on Applications of Computer Vision (WACV), Snowmass Village, Colorado, March 2020.

- Martin Weigert and Uwe Schmidt.
[*Nuclei Instance Segmentation and Classification in Histopathology Images with Stardist*](https://arxiv.org/abs/2203.02284).
The IEEE International Symposium on Biomedical Imaging Challenges (ISBIC), Kolkata, India, March 2022.

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029
