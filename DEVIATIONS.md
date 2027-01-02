# Deliberate deviations

- Format: 1
- Upstream: StarDist 0.9.2, commit e80c6de70069
- Audited: 2027-01-02, 6 rounds
- Not covered: third-party libraries, hardware-specific kernels and TensorFlow internals

### STARDIST-D001: Model backends
- Reason: portability
- Output: numeric
- Upstream: Python models use TensorFlow and Keras.
- Here: The Rust model implementations use Burn or Candle. Floating-point results can vary across backends and devices.

### STARDIST-D002: Prediction and training interfaces
- Reason: api
- Output: none
- Upstream: Python scripts and model methods perform I/O and invoke the selected model.
- Here: Rust exposes typed data and callbacks for loading, prediction and output. Invalid shapes, axes, kernels and model initialization errors are returned as Result values.

### STARDIST-D003: Safe archive and file handling
- Reason: safety
- Output: none
- Upstream: The exchange utilities write artifacts under caller-selected directories.
- Here: Rust validates archive paths and checks output destinations. It uses exclusive creation to avoid overwriting existing artifacts.

### STARDIST-D004: Label assignment ties
- Reason: determinism
- Output: content
- Upstream: Matching uses SciPy linear assignment to prioritize the number of threshold matches and then score.
- Here: A rectangular Hungarian solver uses deterministic iteration and the same objective. Equivalent assignments can select different label pairs.

### STARDIST-D005: 3D suppression
- Reason: performance
- Output: numeric
- Upstream: A Qhull halfspace-intersection filter can reject candidates before voxel overlap is evaluated.
- Here: The Rust path proceeds from cheap bounds to rendered overlap without that filter. Results near the threshold may differ.

### STARDIST-D006: Random sampling
- Reason: determinism
- Output: content
- Upstream: Sampling uses the Python numerical library random generator.
- Here: The port accepts explicit seeds and uses its own generator. A matching seed need not reproduce the same sample sequence.

### STARDIST-D007: OpenCL paths
- Reason: unsupported
- Output: numeric
- Upstream: Optional OpenCL kernels accelerate some image operations.
- Here: The corresponding Rust compatibility entry points use CPU geometry.

### STARDIST-D008: Direct tiled prediction
- Reason: unsupported
- Output: none
- Upstream: the model can run prediction on multiple tiles.
- Here: direct model prediction returns an error for multiple tiles. Configurable prediction callbacks receive the requested tile counts and can implement tiling themselves.
