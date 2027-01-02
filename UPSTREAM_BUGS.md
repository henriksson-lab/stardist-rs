# Upstream bugs

- Format: 1
- Upstream: StarDist 0.9.2, commit e80c6de70069
- Audited: 2027-01-02, 6 rounds
- Not covered: third-party libraries, hardware-specific kernels and TensorFlow internals

### STARDIST-B001: Inferred axes persist across input files
- Type: logic
- Effect: rejects-valid
- Trigger: default
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: stardist/scripts/predict2d.py:65-69 and stardist/scripts/predict3d.py:68-72
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

Both scripts set the shared axes option when reading the first image. A later image with a different supported rank fails the axes check. Rust infers the default for each image.

### STARDIST-B002: Explicit output names fail at write time
- Type: logic
- Effect: rejects-valid
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: stardist/scripts/predict2d.py:25,86 and stardist/scripts/predict3d.py:25,89
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

The argument parser produces a list for a supplied output name. The writer calls a string formatting method on that list. Rust accepts a single filename template.

### STARDIST-B003: Explicit axes are ignored during prediction
- Type: logic
- Effect: wrong-result
- Trigger: option
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: stardist/scripts/predict2d.py:68-82 and stardist/scripts/predict3d.py:71-85
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

Both scripts check the number of axes but omit the supplied order from the prediction call. This can transpose the interpretation of image dimensions. The Rust callback receives the chosen order.

### STARDIST-B004: Ray marching can stop making progress
- Type: numeric
- Effect: hang
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: stardist/lib/stardist2d.cpp:93-116 and stardist/lib/stardist3d.cpp:295-325
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

The native loops terminate only on a change of label or a boundary crossing. At sufficiently large distances, single-precision increments can leave all accumulated coordinates unchanged. A zero direction in an explicit 3D ray mesh has the same effect. Rust checks direction and progress and reports an error.

### STARDIST-B005: Long 3D ray distances overflow signed integer arithmetic
- Type: integer
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: stardist/lib/stardist3d.cpp:316-320
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

Rounded offsets are squared and summed as signed integers before conversion to a floating-point distance. Large objects can exceed the range of this sum. Rust squares the rounded floating-point values directly.

### STARDIST-B006: Ray metadata is evaluated as Python code
- Type: injection (CWE-95)
- Effect: unknown
- Trigger: malformed-file
- Input: database
- Severity: unknown
- Security: possible
- Evidence: read
- Location: stardist/rays3d.py:156-157 and stardist/models/model3d.py:218
- Upstream: found in e80c6de70069; latest checked: e80c6de70069 (2027-01-02); reported: unknown
- Port: fixed

The model loader passes a serialized class name to the Python expression evaluator. This can execute code when loading an untrusted model. Rust dispatches only explicitly supported names. The security classification is based on reading the source.
