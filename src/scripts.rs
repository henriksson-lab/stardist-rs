use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct PredictScriptArgs {
    pub input: Vec<PathBuf>,
    pub outdir: PathBuf,
    pub outname: String,
    pub model: String,
    pub registered_models: Vec<String>,
    pub axes: Option<String>,
    pub n_tiles: Option<Vec<usize>>,
    pub pnorm: [f32; 2],
    pub prob_thresh: Option<f32>,
    pub nms_thresh: Option<f32>,
    pub verbose: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictScriptImage {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictScriptLabels {
    pub data: Vec<u32>,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PredictScriptOutput {
    pub input: PathBuf,
    pub output: PathBuf,
    pub axes: String,
    pub model: String,
    pub n_tiles: Option<Vec<usize>>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PredictScriptError {
    #[error("at least one input file is required")]
    EmptyInput,
    #[error("unknown model: {model}")]
    UnknownModel {
        model: String,
        available: Vec<String>,
    },
    #[error("currently only 2d and 3d images are supported by the prediction script")]
    Unsupported2DInputDim,
    #[error("currently only 3d or 4d images are supported by the prediction script")]
    Unsupported3DInputDim,
    #[error("dimension of input ({image_ndim}) not the same as length of given axes ({axes_len})")]
    AxesLengthMismatch { image_ndim: usize, axes_len: usize },
    #[error("number of tiles does not match the script dimensionality")]
    TilesLengthMismatch,
    #[error("only tiff files supported in 3D for now")]
    NonTiff3DInput,
    #[error("normalization percentiles must be increasing and between 0 and 100")]
    InvalidPercentiles,
    #[error("input dimensions do not match the image buffer")]
    ImageShapeMismatch,
    #[error("prediction callback returned labels with incompatible shape")]
    LabelShapeMismatch,
    #[error("failed script I/O: {0}")]
    Io(String),
}

fn normalize(data: &[f32], percentiles: [f32; 2]) -> Vec<f32> {
    let mut sorted: Vec<_> = data.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_unstable_by(f32::total_cmp);
    if sorted.is_empty() {
        return vec![0.0; data.len()];
    }
    let percentile = |p: f32| {
        // f32 cannot represent the final index of every large image.
        let last = sorted.len() - 1;
        let pos = (f64::from(p) / 100.0) * last as f64;
        let lo = (pos.floor() as usize).min(last);
        let hi = (pos.ceil() as usize).min(last);
        let frac = pos.fract();
        f64::from(sorted[lo]) * (1.0 - frac) + f64::from(sorted[hi]) * frac
    };
    let [min, max] = percentiles.map(percentile);
    if max <= min {
        return vec![0.0; data.len()];
    }
    data.iter()
        .map(|&v| ((f64::from(v) - min) / (max - min)) as f32)
        .collect()
}

fn run<L, P, W>(
    ndim: usize,
    args: PredictScriptArgs,
    mut load_image: L,
    mut predict_instances: P,
    mut write_labels: W,
) -> Result<Vec<PredictScriptOutput>, PredictScriptError>
where
    L: FnMut(&Path) -> Result<PredictScriptImage, PredictScriptError>,
    P: FnMut(
        &str,
        &[f32],
        &[usize],
        &str,
        Option<&[usize]>,
        Option<f32>,
        Option<f32>,
    ) -> Result<PredictScriptLabels, PredictScriptError>,
    W: FnMut(&Path, &PredictScriptLabels) -> Result<(), PredictScriptError>,
{
    if args.input.is_empty() {
        return Err(PredictScriptError::EmptyInput);
    }
    let model = args.model;
    if !Path::new(&model).is_dir() && !args.registered_models.contains(&model) {
        return Err(PredictScriptError::UnknownModel {
            model,
            available: args.registered_models,
        });
    }
    if args
        .n_tiles
        .as_ref()
        .is_some_and(|tiles| tiles.len() != ndim || tiles.contains(&0))
    {
        return Err(PredictScriptError::TilesLengthMismatch);
    }
    let [lo, hi] = args.pnorm;
    if !(0.0 <= lo && lo < hi && hi <= 100.0) {
        return Err(PredictScriptError::InvalidPercentiles);
    }
    std::fs::create_dir_all(&args.outdir).map_err(|err| PredictScriptError::Io(err.to_string()))?;
    let mut outputs = Vec::with_capacity(args.input.len());
    for fname in &args.input {
        if ndim == 3
            && !fname
                .extension()
                .and_then(|v| v.to_str())
                .is_some_and(|v| v.eq_ignore_ascii_case("tif") || v.eq_ignore_ascii_case("tiff"))
        {
            return Err(PredictScriptError::NonTiff3DInput);
        }
        let image = load_image(fname)?;
        let default_axes = match (ndim, image.shape.len()) {
            (2, 2) => "YX",
            (2, 3) => "YXC",
            (3, 3) => "ZYX",
            (3, 4) => "ZYXC",
            (2, _) => return Err(PredictScriptError::Unsupported2DInputDim),
            _ => return Err(PredictScriptError::Unsupported3DInputDim),
        };
        let axes = args.axes.as_deref().unwrap_or(default_axes);
        if axes.len() != image.shape.len() {
            return Err(PredictScriptError::AxesLengthMismatch {
                image_ndim: image.shape.len(),
                axes_len: axes.len(),
            });
        }
        if image.data.is_empty() || crate::element_count(&image.shape) != Some(image.data.len()) {
            return Err(PredictScriptError::ImageShapeMismatch);
        }
        let normalized = normalize(&image.data, args.pnorm);
        let labels = predict_instances(
            &model,
            &normalized,
            &image.shape,
            axes,
            args.n_tiles.as_deref(),
            args.prob_thresh,
            args.nms_thresh,
        )?;
        if labels.shape.len() != ndim
            || crate::element_count(&labels.shape) != Some(labels.data.len())
            || !axes
                .bytes()
                .zip(&image.shape)
                .filter_map(|(axis, &dim)| (!axis.eq_ignore_ascii_case(&b'C')).then_some(dim))
                .eq(labels.shape.iter().copied())
        {
            return Err(PredictScriptError::LabelShapeMismatch);
        }
        let stem = fname
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("image");
        let output = args.outdir.join(args.outname.replace("{img}", stem));
        write_labels(&output, &labels)?;
        outputs.push(PredictScriptOutput {
            input: fname.clone(),
            output,
            axes: axes.to_string(),
            model: model.clone(),
            n_tiles: args.n_tiles.clone(),
        });
    }
    Ok(outputs)
}
pub mod predict2d {
    use super::*;
    pub fn main<L, P, W>(
        args: PredictScriptArgs,
        load_image: L,
        predict_instances: P,
        write_labels: W,
    ) -> Result<Vec<PredictScriptOutput>, PredictScriptError>
    where
        L: FnMut(&Path) -> Result<PredictScriptImage, PredictScriptError>,
        P: FnMut(
            &str,
            &[f32],
            &[usize],
            &str,
            Option<&[usize]>,
            Option<f32>,
            Option<f32>,
        ) -> Result<PredictScriptLabels, PredictScriptError>,
        W: FnMut(&Path, &PredictScriptLabels) -> Result<(), PredictScriptError>,
    {
        run(2, args, load_image, predict_instances, write_labels)
    }
}
pub mod predict3d {
    use super::*;
    pub fn main<L, P, W>(
        args: PredictScriptArgs,
        load_image: L,
        predict_instances: P,
        write_labels: W,
    ) -> Result<Vec<PredictScriptOutput>, PredictScriptError>
    where
        L: FnMut(&Path) -> Result<PredictScriptImage, PredictScriptError>,
        P: FnMut(
            &str,
            &[f32],
            &[usize],
            &str,
            Option<&[usize]>,
            Option<f32>,
            Option<f32>,
        ) -> Result<PredictScriptLabels, PredictScriptError>,
        W: FnMut(&Path, &PredictScriptLabels) -> Result<(), PredictScriptError>,
    {
        run(3, args, load_image, predict_instances, write_labels)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict2d_main_defaults_axes_normalizes_and_writes_named_output() {
        let outdir = std::env::temp_dir().join(format!(
            "stardist_rs_predict2d_script_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&outdir);
        let args = PredictScriptArgs {
            input: vec![PathBuf::from("cell.tif")],
            outdir: outdir.clone(),
            outname: "{img}.stardist.tif".to_string(),
            model: "2D_demo".to_string(),
            registered_models: vec!["2D_demo".to_string()],
            axes: None,
            n_tiles: Some(vec![1, 1]),
            pnorm: [0.0, 100.0],
            prob_thresh: Some(0.4),
            nms_thresh: Some(0.3),
            verbose: false,
        };
        let mut wrote = Vec::<PathBuf>::new();

        let outputs = predict2d::main(
            args,
            |_| {
                Ok(PredictScriptImage {
                    data: vec![0.0, 5.0, 10.0, 15.0],
                    shape: vec![2, 2],
                })
            },
            |model, image, shape, axes, n_tiles, prob_thresh, nms_thresh| {
                assert_eq!(model, "2D_demo");
                assert_eq!(shape, &[2, 2]);
                assert_eq!(axes, "YX");
                assert_eq!(n_tiles, Some(&[1, 1][..]));
                assert_eq!(prob_thresh, Some(0.4));
                assert_eq!(nms_thresh, Some(0.3));
                assert!((image[0] - 0.0).abs() < 1e-6);
                assert!((image[1] - 1.0 / 3.0).abs() < 1e-6);
                assert!((image[2] - 2.0 / 3.0).abs() < 1e-6);
                assert!((image[3] - 1.0).abs() < 1e-6);
                Ok(PredictScriptLabels {
                    data: vec![0, 1, 0, 2],
                    shape: vec![2, 2],
                })
            },
            |path, labels| {
                assert_eq!(labels.shape, vec![2, 2]);
                wrote.push(path.to_path_buf());
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].axes, "YX");
        assert_eq!(outputs[0].output, outdir.join("cell.stardist.tif"));
        assert_eq!(wrote, vec![outdir.join("cell.stardist.tif")]);
        let _ = std::fs::remove_dir_all(outdir);
    }

    #[test]
    fn predict2d_main_reports_unknown_model_like_script_preflight() {
        let err = predict2d::main(
            PredictScriptArgs {
                input: vec![PathBuf::from("cell.tif")],
                outdir: PathBuf::from("."),
                outname: "{img}.stardist.tif".to_string(),
                model: "missing".to_string(),
                registered_models: vec!["2D_demo".to_string()],
                axes: None,
                n_tiles: None,
                pnorm: [1.0, 99.8],
                prob_thresh: None,
                nms_thresh: None,
                verbose: false,
            },
            |_| unreachable!(),
            |_, _, _, _, _, _, _| unreachable!(),
            |_, _| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            PredictScriptError::UnknownModel {
                model: "missing".to_string(),
                available: vec!["2D_demo".to_string()],
            }
        );
    }

    #[test]
    fn predict3d_main_enforces_tiff_suffix_and_defaults_zyx_axes() {
        let non_tiff_err = predict3d::main(
            PredictScriptArgs {
                input: vec![PathBuf::from("volume.png")],
                outdir: PathBuf::from("."),
                outname: "{img}.stardist.tif".to_string(),
                model: "3D_demo".to_string(),
                registered_models: vec!["3D_demo".to_string()],
                axes: None,
                n_tiles: Some(vec![1, 1, 1]),
                pnorm: [1.0, 99.8],
                prob_thresh: None,
                nms_thresh: None,
                verbose: false,
            },
            |_| unreachable!(),
            |_, _, _, _, _, _, _| unreachable!(),
            |_, _| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(non_tiff_err, PredictScriptError::NonTiff3DInput);

        let outdir = std::env::temp_dir().join(format!(
            "stardist_rs_predict3d_script_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&outdir);
        let outputs = predict3d::main(
            PredictScriptArgs {
                input: vec![PathBuf::from("volume.tiff")],
                outdir: outdir.clone(),
                outname: "{img}.stardist.tif".to_string(),
                model: "3D_demo".to_string(),
                registered_models: vec!["3D_demo".to_string()],
                axes: None,
                n_tiles: Some(vec![1, 1, 1]),
                pnorm: [0.0, 100.0],
                prob_thresh: None,
                nms_thresh: None,
                verbose: false,
            },
            |_| {
                Ok(PredictScriptImage {
                    data: vec![1.0; 2 * 3 * 4],
                    shape: vec![2, 3, 4],
                })
            },
            |_, image, shape, axes, n_tiles, _, _| {
                assert_eq!(image.len(), 2 * 3 * 4);
                assert_eq!(shape, &[2, 3, 4]);
                assert_eq!(axes, "ZYX");
                assert_eq!(n_tiles, Some(&[1, 1, 1][..]));
                Ok(PredictScriptLabels {
                    data: vec![0; 2 * 3 * 4],
                    shape: vec![2, 3, 4],
                })
            },
            |_, _| Ok(()),
        )
        .unwrap();

        assert_eq!(outputs[0].axes, "ZYX");
        assert_eq!(outputs[0].output, outdir.join("volume.stardist.tif"));
        let _ = std::fs::remove_dir_all(outdir);
    }

    fn args() -> PredictScriptArgs {
        PredictScriptArgs {
            input: vec!["a.tif".into(), "b.tif".into()],
            outdir: ".".into(),
            outname: "{img}.out".into(),
            model: "test".into(),
            registered_models: vec!["test".into()],
            axes: None,
            n_tiles: None,
            pnorm: [0., 100.],
            prob_thresh: None,
            nms_thresh: None,
            verbose: false,
        }
    }

    #[test]
    fn infers_axes_per_image() {
        let out = predict2d::main(
            args(),
            |path| {
                Ok(PredictScriptImage {
                    data: vec![0.0; 4],
                    shape: if path == Path::new("a.tif") {
                        vec![2, 2]
                    } else {
                        vec![2, 2, 1]
                    },
                })
            },
            |_, _, _, _, _, _, _| {
                Ok(PredictScriptLabels {
                    shape: vec![2, 2],
                    data: vec![1; 4],
                })
            },
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(out[0].axes, "YX");
        assert_eq!(out[1].axes, "YXC");
    }
    #[test]
    fn invalid_percentiles_and_shapes_fail_before_prediction() {
        for pnorm in [[-1., 10.], [1., 101.], [f32::NAN, 1.]] {
            let err = predict3d::main(
                PredictScriptArgs { pnorm, ..args() },
                |_| unreachable!(),
                |_, _, _, _, _, _, _| unreachable!(),
                |_, _| unreachable!(),
            )
            .unwrap_err();
            assert_eq!(err, PredictScriptError::InvalidPercentiles);
        }
        let err = predict2d::main(
            args(),
            |_| {
                Ok(PredictScriptImage {
                    shape: vec![usize::MAX, 2],
                    data: vec![0.0],
                })
            },
            |_, _, _, _, _, _, _| unreachable!(),
            |_, _| unreachable!(),
        )
        .unwrap_err();
        assert_eq!(err, PredictScriptError::ImageShapeMismatch);
    }
}
