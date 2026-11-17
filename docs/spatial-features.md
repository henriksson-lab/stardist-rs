# Candle StarDist2D spatial features

With the `candle` feature, `model::candle::StarDist2D` exposes
`forward_spatial_features(&Tensor) -> Result<Vec<SpatialFeature2D>>`.
It returns pre-pool detail, encoder skips, middle, decoder stages and the final
post-U-Net feature before probability/distance heads. Each entry contains its
name, NCYX tensor and `SpatialFeatureGeometry2D` in input-centre YX coordinates.
This is a feature API, not a new network or preprocessing recipe.

The existing `forward` signature is unchanged and uses the same shared spatial
body with capture disabled. No extra stages are retained on that default path.
Convolution, pooling, upsampling, concatenation and head operations keep their
original order. Feature capture preserves the Candle graph and does not detach.

Geometry records stride, nominal first-centre offset and exact receptive-field
intervals by output phase. For phase p the interval is in input indices at output
p; subsequent cycles shift by `period * stride`. Nearest upsampling makes these
intervals phase dependent. Padding can extend intervals outside finite input;
it does not establish acquired support. These convolution/pooling geometry
centres must not be confused with a detector's independently chosen target-grid
or annotation convention.

For the included grid2/depth3 demo configuration:

| Stage | Channels | Stride | First centre | RF length |
|---|---:|---:|---:|---:|
| pre_pool_0 | 32 | 1 | 0 | 5 |
| encoder_0 | 32 | 2 | .5 | 14 |
| encoder_1 | 64 | 4 | 1.5 | 32 |
| encoder_2 | 128 | 8 | 3.5 | 68 |
| middle | 128 | 16 | 7.5 | 140 |
| decoder_0 | 64 | 8 | 3.5 | 172 |
| decoder_1 | 32 | 4 | 1.5 | 188 |
| decoder_2 | 32 | 2 | .5 | 188 or 204 |
| features | 128 | 2 | .5 | 188 or 204 |

For the final feature, phase0 has interval[-94,93], phases1..6 [-94,109],
and phase7 [-78,109], independently in each axis. This explains why a single
symmetric decoder RF/offset would be misleading. Encoder detail at stride1
retains native spacing; interpolating a coarse feature alone cannot restore it.

Use the existing `try_init`/`load_keras_weights` with the actual matching config.
The local demo checkpoint has38 kernel/bias datasets. The checker validates that
count, finite values, all required shapes and rejects missing/mismatched tensors.
The general loader still has its original behavior; this feature API does not
silently strengthen or weaken unrelated checkpoint rules. Its initial zero
weights are loader destinations, not random training initialization.

A source-bound CPU parity check can be run with:

```
cargo run --release --no-default-features --features candle,hdf5 \
  --example check_candle_spatial_features -- MODEL_DIR PRE_API_BASELINE_JSON FRESH_REPORT
```

The baseline is generated before the API refactor and supplied explicitly;
there is no absolute archive dependency in ordinary tests. The checker compares
prob/dist bit-for-bit, manual final-feature heads, batch1/2 features, all stage
shapes/geometry and finite values. No optimizer or GPU is used.

## Existing dependency backward limitation

On the tested Candle revision `c4e7b3e`, a unique2x2 max passes gradient0.25
instead of1, and a tied2x2 max passes total gradient4 instead of1. The standalone
`check_candle_maxpool_vjp` example records this analytic witness without modifying
Candle. Finite feature backward therefore does **not** admit correct end-to-end
training. Frozen feature extraction is unaffected. Any fix must be made and
tested in the original Candle repository and explicitly pinned by consumers;
do not patch Cargo checkout caches or silently float dependencies.

The local `2D_demo` weights are byte-identical to upstream's tracked2019 commit
`d2697c27`, described by its notebooks as a previously trained microscopy demo
using the DSB2018 example workflow. This is not evidence for a foundation model,
cleared-pancreas transfer accuracy or a reconstructed exact training history.
