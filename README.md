# decurtain

An automatic adaptive PDHG pipeline removes stripe noise from NumPy images.
For advanced control, the manual PDHG core is available through PyTorch.

## Install

```bash
pip install decurtain
```

The package is installed as `decurtain` and imported as `destripe`. It continues
the PyPI project `destripe`, which stays at 0.1.3. Both provide the same module, so
remove the old one first:

```bash
pip uninstall destripe
```

Requires Python 3.10 or later.

## Automatic Usage

In most cases, call `destripe` directly:

```python
from destripe import destripe

clean = destripe(image)
```

`image` can have shape `(H, W)`, `(H, W, 1)`, or `(H, W, 3)`. The output keeps
the input shape and dtype. Set `process_size=None` to run the solver at the
original resolution, which is the default, or use a positive long-edge target
such as `process_size=512` to try a smaller working solver. Set `proj=False` only when unclipped floating output is required.

Stripes are detected when they are vertical, or tilted by about 27 or 45 degrees
to either side. Other angles, including horizontal, are left unchanged; rotate
the image so that the stripes become vertical:

```python
clean = np.rot90(destripe(np.rot90(image)), -1)
```

Integer results are rounded to the nearest level. Broad shading that varies much
more slowly than the stripes is returned to the image after solving.

### Limitations

- Run `destripe` only on images that contain stripes, not over a mixed batch.
  Clean images can be mistaken for striped ones and changed noticeably,
  especially photos, bold text, aligned fibers, milled grooves, and other
  directional texture.
- Fine texture is softened along with the stripes. When the stripes are fainter
  than the texture, the result can be further from the true scene than the input.
- When stripes run in several directions, one call usually removes only the
  strongest. Call `destripe` again on the result to remove the next one.
- Grain edges can add a false diagonal direction. When that happens next to a
  sharp vertical boundary, the image is returned unchanged; moving the crop by a
  few pixels usually helps.
- Stripes much wider than about 8 pixels are treated as scene content.
- Faint stripes may be left in place. If the output equals the input, no stripes
  were accepted: try a smaller crop, or set the direction yourself with
  `UniversalStripeRemover(directions=[0])`.
- Crop SEM frames to the milled face first. A data bar, the background, or a
  black border can hide the stripes or keep most regions from showing them.
- Masks of NumPy masked arrays are ignored.
- A few extreme outlier pixels compress the normalized range and can hide the
  stripes. Clip them first.

### How It Works

Stripe directions and global regularization are always estimated from the
original resolution. When a large image shows no stripes as a whole, it is split
into regions of about 256 pixels, and a direction is accepted when more than half
of them show it. This finds curtaining that changes from grain to grain. The working solver correction is resized back and refined
against the original image. Refinement fixes directional support and correction
budgets from the initial solver output. All passes share those budgets: before
range projection, their combined additional RMS correction cannot exceed the
initial solver correction RMS, and each direction also has its own budget.
Resized results allow up to eight passes; native results use one. This bounds
amplification of a mistaken solver correction, but does not establish that the
initial correction is stripe noise.

If a refinement budget prevents further correction on a resized result, or
downsampling loses a detected direction, the pipeline falls back to the native
solver. Resized results are also checked at
the original resolution and retried natively when they fail to remove at least
half of the detected directional energy. This avoids silently returning an
aliased or under-corrected image. Consequently, `process_size` is a best-effort
speed and memory hint rather than a hard limit. Targets that would save fewer
than 20% of pixels are treated as native to avoid paying resize, validation,
and refinement costs without a meaningful solver reduction. Fine stripes usually
disappear when downsampled, so they are solved natively whatever the target; on
a CPU this can take about a minute for a 2048 by 2048 image, growing with the
pixel count, and the attempt at
the smaller size adds to that time.

The automatic path runs the PDHG solver on the selected directions with local
2-by-2 tile weights. Small working images stay on CPU to avoid GPU launch overhead. If
multiple directions coincide with a sparse scene structure, the pipeline
conservatively leaves the input unchanged to avoid subtracting overlapping
structure projections. When repeated directional evidence is too weak relative
to the image high-pass energy, it returns the input unchanged instead of forcing
a stripe direction. The public API intentionally has no adaptive tuning level;
the quality-oriented solver configuration is kept internal and deterministic.

## Manual PDHG Core

Use `UniversalStripeRemover` when the direction and regularization weights must
be controlled explicitly:

```python
from destripe import UniversalStripeRemover

remover = UniversalStripeRemover(
    mu1=1 / 3,
    mu2=1 / 300,
    directions=[0],
    device="cpu",
)
clean = remover.process(image, iterations=500)
```

The manual API expects real, non-empty arrays or tensors with shape `(H, W)`
or `(N, H, W)`. Values are used directly; normalize them to `[0, 1]` when using
the default projection. Results are PyTorch tensors on CPU. Floating input
precision is preserved, except that `float64` becomes `float32` on MPS devices and
`longdouble` becomes `float64`; integer inputs are converted to `float32`. NumPy
views with negative strides and arrays with non-native byte order are accepted
without modifying the input.
`process_tiled(image, tiles=2)` accepts `(H, W)` or `(1, H, W)`, batches tiles
in row-major order, and blends their overlap into an `(H, W)` result.

Mode `0` targets vertical stripes; modes `1` through `4` target the supported
diagonal directions. Passing `directions=None` uses all five modes.

## Upgrading from destripe 0.1.x

Version 0.2 changes the public API:

- `destripe()` now estimates its parameters. It accepts only `process_size` and
  `proj`, both keyword-only. `mu1`, `mu2`, `iterations`, `tol`, `tiles`,
  `overlap`, `device`, and `verbose` were removed. Use
  `UniversalStripeRemover` to control the solver explicitly.
- `UniversalStripeRemover.process()` and `process_tiled()` no longer accept
  `tol`; the solver always runs the requested number of iterations.
- Python 3.9 is no longer supported, and `opencv-python-headless` is a new
  dependency.

## Package Responsibilities

- `ops.py` owns public NumPy validation, normalization, channel handling, and
  dtype restoration.
- `preprocess.py` owns luma conversion and image/solver resizing primitives.
- `automatic.py` owns detection-to-solver orchestration, working-resolution
  fallback, tiling policy, and native residual refinement.
- `adaptive/drift.py` returns scene shading absorbed by the solver.
- `adaptive/analysis.py`, `profiles.py`, and `structure.py` separately own
  high-pass analysis, directional profile statistics, and sparse scene
  protection.
- `core/remover.py` owns the public manual facade and shared image validation
  and tensor preparation. `solver.py` moves the prepared floating batch to the
  computation device and owns PDHG state updates; `operators.py` owns tensor
  stencils.
- `core/tiling.py` owns tile geometry, reflection padding, row-major batches,
  and cosine blending. It has no solver or adaptive-analysis dependencies.

## Validation Scope

The bundled `asset/sample.jpeg` is the visual reference for the automatic path.
Because no paired ground truth exists, tests compare detected directions and
residual directional energy across native and working resolutions. The notebook
and visual inspection remain the final qualitative check.

Synthetic tests separately measure residual error in stripe-contaminated areas,
changes to uncontaminated areas, and scene-edge contrast in the final output
after structure restoration and optional clipping. Clean text and two-dimensional
texture cases check unnecessary correction. Repeated-refinement tests cover
shared budgets across directions and passes, continued removal of supported
stripes, and native retry after a resized correction exhausts its budget.
These checks do not guarantee separation of scene texture that is indistinguishable
from stripe noise. The runtime directional-energy check remains an under-correction
check, not a general structure-preservation test.

## Reference

- https://github.com/NiklasRottmayer/General-Stripe-Removal
