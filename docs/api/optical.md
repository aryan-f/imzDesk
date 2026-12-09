# Optical images

`imzdesk.optical`

Optical images: ordinary pictures and whole-slide images behind one interface.

`open_optical` picks the backend: `SlideImage` for anything
OpenSlide recognises, `PillowImage` for everything else.

## `OpticalImage` {#opticalimage}

```python
class OpticalImage(path: str | os.PathLike)  # bases: ABC
```

An RGB optical image, possibly a multi-resolution whole-slide image.

Subclasses provide the pyramid levels and a region reader; everything else
is built on top here. Coordinates follow the package convention: points
are `(y, x)` and shapes are `(height, width)`, in level-0 pixels
unless stated otherwise. Instances are context managers.

**Parameters**

- **`path`** : `path-like` — Image file.

**Attributes**

- **`path`** : `Path` — Image file.

### Format-specific {#opticalimage--format-specific}

#### `OpticalImage.level_shapes` <Badge type='info' text='property' /> {#opticalimage-level_shapes}

Type: `list[tuple[int, int]]`

Shape `(height, width)` of every pyramid level, largest first.

#### `OpticalImage.mpp` <Badge type='info' text='property' /> {#opticalimage-mpp}

Type: `tuple[float, float] | None`

Level-0 resolution `(y_mpp, x_mpp)` in microns per pixel, if known.

### Levels and regions {#opticalimage--levels-and-regions}

#### `OpticalImage.shape` <Badge type='info' text='property' /> {#opticalimage-shape}

Type: `tuple[int, int]`

Level-0 shape `(height, width)`.

#### `OpticalImage.n_levels` <Badge type='info' text='property' /> {#opticalimage-n_levels}

Type: `int`

Number of pyramid levels.

#### `OpticalImage.level_downsamples` <Badge type='info' text='property' /> {#opticalimage-level_downsamples}

Type: `list[float]`

Downsample factor of each level relative to level 0.

#### `OpticalImage.best_level()` {#opticalimage-best_level}

```python
best_level(downsample: float) -> int
```

Return the coarsest level that is at least as detailed as `downsample`.

**Parameters**

- **`downsample`** : `float` — Desired downsample factor relative to level 0.

**Returns**

- `int` — Level index.

#### `OpticalImage.read_region()` {#opticalimage-read_region}

```python
read_region(y: int, x: int, h: int, w: int, *, level: int = 0) -> np.ndarray
```

Read a rectangular region, padding out-of-bounds areas with white.

**Parameters**

- **`y`** : `int` — Top-left corner in `level` pixels.
- **`x`** : `int` — Top-left corner in `level` pixels.
- **`h`** : `int` — Region size in `level` pixels.
- **`w`** : `int` — Region size in `level` pixels.
- **`level`** : `int` — Pyramid level.

**Returns**

- `ndarray of uint8, shape (h, w, 3)`

#### `OpticalImage.read_level()` {#opticalimage-read_level}

```python
read_level(level: int) -> np.ndarray
```

Read a whole pyramid level.

**Parameters**

- **`level`** : `int` — Pyramid level. Beware that level 0 of a whole-slide image can be tens of gigabytes.

**Returns**

- `ndarray of uint8, shape (h, w, 3)`

#### `OpticalImage.thumbnail()` {#opticalimage-thumbnail}

```python
thumbnail(max_side: int = 512) -> np.ndarray
```

Return the whole image downscaled so its longer side is `max_side`.

**Parameters**

- **`max_side`** : `int` — Length of the longer side of the result.

**Returns**

- `ndarray of uint8, shape (h, w, 3)`

#### `OpticalImage.close()` {#opticalimage-close}

```python
close() -> None
```

Release file handles. Safe to call more than once.

## `PillowImage` {#pillowimage}

```python
class PillowImage(path: str | os.PathLike)  # bases: OpticalImage
```

Optical image read with Pillow (PNG, JPEG, BMP, plain TIFF, …).

The image is decoded once and kept in memory; lower-resolution levels are
derived by repeated halving until the longer side is at most 512 pixels.

**Parameters**

- **`path`** : `path-like` — Image file.

### Properties {#pillowimage--properties}

#### `PillowImage.level_shapes` <Badge type='info' text='property' /> {#pillowimage-level_shapes}

Type: `list[tuple[int, int]]`

Shape of every derived level, largest first.

#### `PillowImage.mpp` <Badge type='info' text='property' /> {#pillowimage-mpp}

Type: `None`

Always `None`: DPI tags in ordinary images are rarely trustworthy.

## `SlideImage` {#slideimage}

```python
class SlideImage(path: str | os.PathLike)  # bases: OpticalImage
```

Whole-slide image read through OpenSlide.

Supports every format OpenSlide does, e.g. Hamamatsu `.ndpi`, Aperio
`.svs`, MIRAX `.mrxs` and tiled pyramidal TIFF. Transparent areas are
composited onto white.

**Parameters**

- **`path`** : `path-like` — Slide file.

### Properties {#slideimage--properties}

#### `SlideImage.slide` <Badge type='info' text='property' /> {#slideimage-slide}

Type: `openslide.OpenSlide`

The underlying OpenSlide handle.

#### `SlideImage.level_shapes` <Badge type='info' text='property' /> {#slideimage-level_shapes}

Type: `list[tuple[int, int]]`

Shape of every level stored in the slide.

#### `SlideImage.mpp` <Badge type='info' text='property' /> {#slideimage-mpp}

Type: `tuple[float, float] | None`

Resolution from the slide's `openslide.mpp-*` properties.

### Methods {#slideimage--methods}

#### `SlideImage.close()` {#slideimage-close}

```python
close() -> None
```

Close the slide.

## Functions {#functions}

### `open_optical()` {#open_optical .ignore-header}

```python
open_optical(path: str | os.PathLike) -> OpticalImage
```

Open an optical image with the most suitable backend.

**Parameters**

- **`path`** : `path-like` — Image file.

**Returns**

- `OpticalImage` — A `SlideImage` if OpenSlide can read the file, otherwise a `PillowImage`.

**Raises**

- `FileNotFoundError` — If `path` is not a file.
- `PIL.UnidentifiedImageError` — If neither backend can read the file.
