<h1 align="center">decurtain</h1>

<p align="center">Remove curtaining and stripe artifacts from SEM and FIB-SEM images in one line of Python.</p>

<p align="center">
  <a href="https://pypi.org/project/decurtain/"><img src="https://img.shields.io/pypi/v/decurtain" alt="PyPI"></a>
  <a href="https://github.com/phykn/decurtain/actions/workflows/test.yml"><img src="https://github.com/phykn/decurtain/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
  <a href="https://colab.research.google.com/github/phykn/decurtain/blob/main/notebooks/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/phykn/decurtain/main/asset/before-after.jpg" alt="FIB-SEM battery electrode with vertical curtaining, before and after decurtain">
</p>
<p align="center"><sub>FIB-SEM of an NMC811 battery electrode, default settings. Data: Donoghue et al., <a href="https://doi.org/10.5281/zenodo.17176807">Battery Imaging Library</a>, CC BY 4.0; cropped, processed and labeled.</sub></p>

- **No tuning**: stripe direction and strength are estimated from the image
- **No training data or model weights**: a variational method, not a neural network
- **Drop-in**: NumPy array in, same shape and dtype out, for grayscale and RGB
- **Large frames**: finds curtaining that changes from grain to grain
- **CPU or GPU**: runs on PyTorch, with a manual API when you need full control

## Install

```bash
pip install decurtain
```

Requires Python 3.10 or later. The package is installed as `decurtain` and imported
as `destripe`. If you have the older `destripe` package, run `pip uninstall destripe`
first, because both provide the same module.

## Quick start

```python
import cv2
from decurtain import destripe

image = cv2.imread("sem.tif", cv2.IMREAD_UNCHANGED)
clean = destripe(image)
cv2.imwrite("clean.tif", clean)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/phykn/decurtain/main/asset/sample-result.jpg" alt="Input, result, and the removed stripes">
</p>
<p align="center"><sub>The bundled <code>asset/sample.jpeg</code>. The removed component is shown at three times its contrast.</sub></p>

`image` can have shape `(H, W)`, `(H, W, 1)`, or `(H, W, 3)`. Integer results are
rounded to the nearest level.

| Option | Default | Meaning |
|---|---|---|
| `process_size` | `None` | Long-edge size for a smaller, faster solve. `None` uses the original resolution. Fine stripes are still solved at full size. |
| `proj` | `True` | Clip the result to the valid range. Set `False` for unclipped floating output. |

**Horizontal stripes.** Stripes are detected when they are vertical, or tilted by
about 27 or 45 degrees to either side. Rotate the image for horizontal ones:

```python
import numpy as np

clean = np.rot90(destripe(np.rot90(image)), -1)
```

**Speed.** On a CPU, a 2048 by 2048 image can take about a minute. Time and memory
grow with the pixel count.

## Limitations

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

## Manual control

Use `UniversalStripeRemover` when the direction and regularization weights must
be controlled explicitly:

```python
from decurtain import UniversalStripeRemover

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

## Upgrading from decurtain 0.1.x

Version 0.2 changes the public API:

- `destripe()` now estimates its parameters. It accepts only `process_size` and
  `proj`, both keyword-only. `mu1`, `mu2`, `iterations`, `tol`, `tiles`,
  `overlap`, `device`, and `verbose` were removed. Use
  `UniversalStripeRemover` to control the solver explicitly.
- `UniversalStripeRemover.process()` and `process_tiled()` no longer accept
  `tol`; the solver always runs the requested number of iterations.
- Python 3.9 is no longer supported, and `opencv-python-headless` is a new
  dependency.

## Citation

The underlying variational model is from this paper. Please cite it if `decurtain`
helps your research:

> N. Rottmayer, C. Redenbach, F. O. Fahrbach, "A universal and effective variational
> method for destriping: application to light-sheet microscopy, FIB-SEM and remote
> sensing images," Optics Express. https://doi.org/10.1364/OE.542868

The authors' own code is at
[General-Stripe-Removal](https://github.com/NiklasRottmayer/General-Stripe-Removal).
To cite this software, use "Cite this repository" on GitHub.

## Contributing

If an image does not come out well, please
[open an issue](https://github.com/phykn/decurtain/issues) with a crop you can share.
To run the tests:

```bash
git clone https://github.com/phykn/decurtain
cd decurtain
uv run --with pytest python -m pytest
```

## License

MIT
