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

- **No tuning**: stripe angle and strength are estimated from the image
- **No training data or model weights**: a robust fit to the image itself, not a neural network
- **Drop-in**: NumPy array in, same shape and dtype out, for grayscale and RGB
- **Large frames**: finds curtaining that changes from grain to grain
- **CPU or GPU**: runs on PyTorch, with a manual API when you need full control

## Install

```bash
pip install decurtain
```

Requires Python 3.10 or later.

## Quick start

```python
import cv2
from decurtain import decurtain

image = cv2.imread("sem.tif", cv2.IMREAD_UNCHANGED)
clean = decurtain(image)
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
| `process_size` | `None` | Fewer rows along the stripes, for a faster fit of those that change from grain to grain. `None` uses every second row. Across the stripes, the image keeps its full size. |
| `proj` | `True` | Clip the result to the valid range. Set `False` for unclipped floating output. |

**Stripe angle.** Faint stripes are found at any angle in images of about 200 pixels
a side or more. In smaller images the faintest are missed. If the angle changes
evenly from one side to the other, it is fitted on both sides in images of at least 512
pixels a side. Strong lines
are found at any angle up to 67 degrees from vertical in images of at least 128 pixels a
side, even a single one. Two cases still need stripes that are vertical, or tilted by
about 27 or 45 degrees to either side: images under 640 pixels with dense stripes about
as strong as the contrast between grains, and images under 96 pixels a side, where the
stripes must also be clearly stronger than the noise. Wide bands and strong lines within about 20
degrees of horizontal are kept, because they are more likely layers. Rotate the image
if they are stripes:

```python
import numpy as np

clean = np.rot90(decurtain(np.rot90(image)), -1)
```

**Speed.** With four CPU cores, a 2048 by 2048 image takes three to five seconds. Time and
memory grow with the pixel count.

**How it works.** Next to an edge of a grain or pore, neighboring lines differ a lot, and
elsewhere only by the stripes. The most common step between two lines is therefore that of
the stripes, and all steps together give the brightness of each line. This is fitted in two
separate sets of rows, and only what both agree on is removed. If the rest still has
stripes that end or change along the lines, a second fit finds their value at each pixel.

## Limitations

- Images of grains and pores without stripes normally come back unchanged. Photos,
  text, aligned fibers, long parallel grains, milled grooves, and other parallel lines
  can still be mistaken for stripes, so run `decurtain` only on images that contain
  stripes.
- Fine texture is softened along with the stripes. When the stripes are fainter
  than the texture, the result can be further from the true scene than the input.
- In images of about 256 pixels, wide pores that lie along faint stripes and cover much of
  the image can leave the result further from the true scene than the input.
- Narrow pores are kept, though under strong stripes those along them can lose about a
  tenth of their depth.
- Straight gaps across the whole image are kept, because the scene does not show through
  them. A stripe so dark that nothing shows through it is kept for the same reason. In
  images of about 256 pixels, a pore or grain edge beside a strong line can hide it.
- Long bright rims along the stripes get a little darker, most of all when the stripes
  change from grain to grain.
- When stripes run in several directions, one call removes only the strongest. Call
  `decurtain` again on the result to remove the next one. Two directions of similar
  strength can both be left in place. If they are strong, set both yourself, for
  example with `UniversalStripeRemover(directions=[0, 2])`.
- Wide bands and soft shadows are removed if they run straight across the image at the
  same angle as finer stripes. Those much wider than about a tenth of the image are left
  as shading.
- Straight layers and boundaries that run exactly along fine stripes lose contrast with
  the wide bands. Where a strong line ends inside the image, it is removed only in part,
  and the rest of its path can get a trace of the opposite brightness.
- The faintest stripes may be left in place. If the output equals the input, no
  stripes were found: try a crop that they fill, or set the direction yourself with
  `UniversalStripeRemover(directions=[0])`.
- Empty borders and information bars along the image edges are left as they are, unless
  the stripes run on into them. A smooth layer along the left or right edge can be taken
  for such a border, and sometimes keeps its strong lines. Crop the image to the
  milled face if other areas without stripes cover much of it, because they can hide
  the stripes.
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

## Citation

The variational model behind `UniversalStripeRemover` is from this paper. Please cite it if
it helps your research:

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
