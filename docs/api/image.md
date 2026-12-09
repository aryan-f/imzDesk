# Images

`imzdesk.image`

Mass spectrometry images and pixel selections.

## `Image` {#image}

```python
class Image(
    imzml: str | os.PathLike,
    ibd: str | os.PathLike | None = None,
    *,
    index: ImzMLIndex | None = None,
)
```

A mass spectrometry image stored as imzML + ibd, with its sidecar files.

Construction only parses the imzML metadata; the binary data is
memory-mapped and read on demand, so images far larger than memory can be
opened. Nothing is cached on disk: expensive results such as
`binned` are recomputed on every call unless you keep them.

Sidecar files in `.imzDesk/` next to the imzML hold metadata, labels,
the crop, the associated optical image and its registration. Properties
re-read them on every access, so they always reflect the files.

**Parameters**

- **`imzml`** : `path-like` — Path to the `.imzML` file.
- **`ibd`** : `path-like` — Path to the binary file. Defaults to the sibling with the same stem.
- **`index`** : `ImzMLIndex` — A previously parsed index of `imzml`, to skip parsing.

**Attributes**

- **`path`** : `Path` — Absolute path of the imzML file (symlinks are not resolved).
- **`ibd_path`** : `Path` — Absolute path of the ibd file.
- **`index`** : `ImzMLIndex` — Parsed imzML metadata.
- **`sidecar`** : `SidecarPaths` — Locations of the sidecar files.

**Examples**

```python
>>> img = Image("slide.imzML")
>>> img.shape, img.mpp
((204, 230), (100.0, 100.0))
>>> pixels, y = img.labeled_pixels()
>>> X = pixels.binned(width=1.0)  # (k, n_bins) features of the labeled pixels
```

### Basic properties {#image--basic-properties}

#### `Image.name` <Badge type='info' text='property' /> {#image-name}

Type: `str`

File stem, e.g. `"slide"` for `slide.imzML`.

#### `Image.reader` <Badge type='info' text='property' /> {#image-reader}

Type: `IbdReader`

Memory-mapped reader of the binary data, opened on first use.

#### `Image.shape` <Badge type='info' text='property' /> {#image-shape}

Type: `tuple[int, int]`

Raster shape `(height, width)`.

#### `Image.mpp` <Badge type='info' text='property' /> {#image-mpp}

Type: `tuple[float, float] | None`

Pixel size `(y_mpp, x_mpp)` in microns, if the file declares it.

#### `Image.mode` <Badge type='info' text='property' /> {#image-mode}

Type: `Literal['continuous', 'processed']`

Storage mode: `"continuous"` (one shared m/z axis) or `"processed"`.

#### `Image.spectrum_type` <Badge type='info' text='property' /> {#image-spectrum_type}

Type: `Literal['profile', 'centroid', 'unknown']`

Whether the spectra are profile or centroided, as declared.

#### `Image.n_spectra` <Badge type='info' text='property' /> {#image-n_spectra}

Type: `int`

Number of spectra (pixels with data).

#### `Image.coords` <Badge type='info' text='property' /> {#image-coords}

Type: `np.ndarray`

Zero-based `(y, x)` of each spectrum, shape `(n_spectra, 2)`.

#### `Image.pixel_index` <Badge type='info' text='property' /> {#image-pixel_index}

Type: `np.ndarray`

Spectrum index at each pixel, `-1` where there is none; `(h, w)` int64.

#### `Image.mask` <Badge type='info' text='property' /> {#image-mask}

Type: `np.ndarray`

Boolean `(h, w)` raster, `True` where a spectrum exists.

#### `Image.mz_range` <Badge type='info' text='property' /> {#image-mz_range}

Type: `tuple[float, float]`

Overall `(min, max)` m/z across all spectra.

Taken from the imzML when every spectrum declares its range; otherwise
the first and last value of every m/z array are read.

### Pixels {#image--pixels}

#### `Image.raster()` {#image-raster}

```python
raster(values: np.typing.ArrayLike, fill: float = np.nan) -> np.ndarray
```

Scatter per-spectrum values onto the image grid.

**Parameters**

- **`values`** : `array-like of shape (n_spectra, ...)` — One value (or vector) per spectrum, in spectrum order.
- **`fill`** : `float` — Value for pixels without a spectrum. For integer and boolean inputs `nan` is replaced by `0`.

**Returns**

- `ndarray of shape (h, w, ...)`

#### `Image.select()` {#image-select}

```python
select(mask: np.typing.ArrayLike) -> PixelSelection
```

Select the pixels where `mask` is true.

**Parameters**

- **`mask`** : `array-like of bool, shape (h, w)` — Pixels to select. Pixels without a spectrum are ignored.

**Returns**

- `PixelSelection` — Indices in ascending spectrum order.

#### `Image.select_indices()` {#image-select_indices}

```python
select_indices(indices: np.typing.ArrayLike) -> PixelSelection
```

Select pixels by spectrum index.

**Parameters**

- **`indices`** : `array-like of int` — Spectrum indices, in any order.

**Returns**

- `PixelSelection`

#### `Image.labeled_pixels()` {#image-labeled_pixels}

```python
labeled_pixels(*, crop: bool = True) -> tuple[PixelSelection, np.ndarray]
```

Return the annotated pixels and their class ids.

This is the usual starting point for training a pixel classifier.

**Parameters**

- **`crop`** : `bool` — Only return pixels inside `crop`.

**Returns**

- **`selection`** : `PixelSelection` — Pixels with a class (*Background* included) and a spectrum.
- **`y`** : `ndarray of uint8, shape (k,)` — Class id of each selected pixel, aligned with `selection`. See `label_classes` for the names; `0` is *Background*.

**Examples**

```python
>>> pixels, y = img.labeled_pixels()
>>> X = pixels.binned()
```

### Spectra {#image--spectra}

#### `Image.spectrum()` {#image-spectrum}

```python
spectrum(y: int, x: int) -> tuple[np.ndarray, np.ndarray]
```

Return the spectrum at pixel `(y, x)`.

**Parameters**

- **`y`** : `int` — Pixel position.
- **`x`** : `int` — Pixel position.

**Returns**

- `mz, intensity : ndarray` — Copies of the m/z and intensity arrays.

**Raises**

- `KeyError` — If the pixel is outside the image or has no spectrum.

#### `Image.tic()` {#image-tic}

```python
tic(*, progress: Progress | None = None) -> np.ndarray
```

Total ion current image.

Uses the per-spectrum TIC declared in the imzML when every spectrum has
one (no binary data is read); otherwise sums the intensities.

**Parameters**

- **`progress`** : `callable` — Called with the completed fraction while scanning.

**Returns**

- `ndarray of float32, shape (h, w)` — `nan` where there is no spectrum.

#### `Image.tic_values()` {#image-tic_values}

```python
tic_values(*, progress: Progress | None = None) -> np.ndarray
```

Per-spectrum total ion current.

**Parameters**

- **`progress`** : `callable` — Called with the completed fraction while scanning.

**Returns**

- `ndarray of float32, shape (n_spectra,)`

#### `Image.bin_edges()` {#image-bin_edges}

```python
bin_edges(width: float = 1.0, mz_range: tuple[float, float] | None = None) -> np.ndarray
```

Edges of the m/z bins used by `binned`.

**Parameters**

- **`width`** : `float` — Bin width in Da.
- **`mz_range`** : `tuple of float` — `(lo, hi)`. Defaults to the image's m/z range, widened to multiples of `width` (past the highest m/z, so it falls in the last bin), so that images binned with the same width share a grid.

**Returns**

- `ndarray of float64, shape (n_bins + 1,)`

#### `Image.binned()` {#image-binned}

```python
binned(
    width: float = 1.0,
    mz_range: tuple[float, float] | None = None,
    *,
    indices: np.typing.ArrayLike | None = None,
    out: np.ndarray | None = None,
    progress: Progress | None = None,
) -> np.ndarray
```

Spectra summed into fixed-width m/z bins.

This is the feature matrix most analyses start from. It is computed in
one sequential pass over the binary file. Peaks outside the bin range
are dropped.

**Parameters**

- **`width`** : `float` — Bin width in Da.
- **`mz_range`** : `tuple of float` — `(lo, hi)` m/z range; see `bin_edges`.
- **`indices`** : `array-like of int` — Only bin these spectra, in this order. Defaults to all spectra.
- **`out`** : `ndarray of shape (k, n_bins)` — Array to write into instead of allocating one, e.g. a `numpy.memmap` to keep the result on disk.
- **`progress`** : `callable` — Called with the completed fraction while scanning.

**Returns**

- `ndarray of float32, shape (k, n_bins)` — `out` if given. Row `j` belongs to spectrum `indices[j]` (or `j` when all spectra are binned).

#### `Image.mean_spectrum()` {#image-mean_spectrum}

```python
mean_spectrum(
    *,
    indices: np.typing.ArrayLike | None = None,
    progress: Progress | None = None,
) -> tuple[np.ndarray, np.ndarray]
```

Mean spectrum over all pixels, or over some of them.

In continuous mode this is exact. In processed mode, spectra are
accumulated on a regular grid whose spacing matches the median spacing
of the longest spectrum of the image (capped at 200,000 points), so
the mean spectra of different regions share a grid.

**Parameters**

- **`indices`** : `array-like of int` — Only average these spectra (e.g. `image.pixel_index[mask]`, leaving out the `-1` of pixels without one). Defaults to all spectra; repeated indices count once.
- **`progress`** : `callable` — Called with the completed fraction while scanning.

**Returns**

- `mz, intensity : ndarray of float32`

### Metadata {#image--metadata}

#### `Image.metadata` <Badge type='info' text='property' /> {#image-metadata}

Type: `ImageMetadata`

User metadata: Subject ID and custom fields.

#### `Image.save_metadata()` {#image-save_metadata}

```python
save_metadata(metadata: ImageMetadata) -> None
```

Persist user metadata.

**Parameters**

- **`metadata`** : `ImageMetadata` — New metadata.

### Crop {#image--crop}

#### `Image.crop` <Badge type='info' text='property' /> {#image-crop}

Type: `Crop | None`

The region of interest, or `None` for the whole image.

Cropping never changes the file: it marks the part of the image that
is shown and modelled. Coordinates (labels, registration) stay in the
full image frame. A stored crop is clipped to the image.

#### `Image.save_crop()` {#image-save_crop}

```python
save_crop(crop: Crop | tuple[int, int, int, int] | None) -> None
```

Set or clear the crop.

**Parameters**

- **`crop`** : `Crop or tuple of int or None` — `(y0, x0, y1, x1)` with half-open bounds, or `None` for the whole image. A crop covering the whole image is stored as `None`.

#### `Image.crop_mask` <Badge type='info' text='property' /> {#image-crop_mask}

Type: `np.ndarray`

Boolean `(h, w)` raster, `True` inside `crop` (everywhere without one).

### Labels {#image--labels}

#### `Image.labels` <Badge type='info' text='property' /> {#image-labels}

Type: `np.ndarray`

Label raster, `(h, w)` uint8 of class ids.

`0` (`BACKGROUND`) is the *Background* class and
`255` (`UNLABELED`) marks pixels without a class. A
stored raster whose shape does not match the image is ignored, as if
nothing were labeled.

#### `Image.label_classes` <Badge type='info' text='property' /> {#image-label_classes}

Type: `list[LabelClass]`

The classes the label ids stand for; *Background* (id `0`) is always one.

#### `Image.save_labels()` {#image-save_labels}

```python
save_labels(
    labels: np.typing.ArrayLike,
    classes: list[LabelClass] | None = None,
) -> None
```

Persist the label raster and, optionally, its classes.

**Parameters**

- **`labels`** : `array-like of int, shape (h, w)` — Class ids: `0` for *Background*, `255` for unlabeled.
- **`classes`** : `list of LabelClass` — Replace the stored classes (*Background* is added when missing). When omitted the stored classes are kept.

**Raises**

- `ValueError` — If the shape is wrong, an id is out of range, or a used id has no class (when classes are given or already stored).

#### `Image.save_label_classes()` {#image-save_label_classes}

```python
save_label_classes(classes: list[LabelClass]) -> None
```

Persist the classes without touching the raster (e.g. to rename one).

**Parameters**

- **`classes`** : `list of LabelClass` — New classes.

### Optical images {#image--optical-images}

#### `Image.optical_links` <Badge type='info' text='property' /> {#image-optical_links}

Type: `list[OpticalLink]`

The associated optical images as stored, most recently selected first.

#### `Image.opticals` <Badge type='info' text='property' /> {#image-opticals}

Type: `list[LinkedOptical]`

Every associated optical image, most recently selected first.

`opticals[0]` is the one last picked in the workbench, the one
`optical`, `optical_mpp` and `transform` refer to.
Each comes with its own registration.

**Examples**

```python
>>> for linked in img.opticals:
...     print(linked.path.name, linked.transform is not None)
```

#### `Image.optical_link` <Badge type='info' text='property' /> {#image-optical_link}

Type: `OpticalLink | None`

The current optical image's link, as stored, or `None`.

#### `Image.optical_path` <Badge type='info' text='property' /> {#image-optical_path}

Type: `Path | None`

Absolute path of the current optical image, or `None`.

#### `Image.optical` <Badge type='info' text='property' /> {#image-optical}

Type: `OpticalImage | None`

The current optical image, opened on first access, or `None`.

#### `Image.optical_mpp` <Badge type='info' text='property' /> {#image-optical_mpp}

Type: `tuple[float, float] | None`

Current optical image's level-0 resolution: the stored override, else the file's own.

#### `Image.link_optical()` {#image-link_optical}

```python
link_optical(
    path: str | os.PathLike,
    mpp: tuple[float, float] | None = None,
) -> LinkedOptical
```

Associate an optical image and make it the current one.

An image already linked is moved to the front, keeping its
registration; `mpp` replaces its resolution override. Other links
and their registrations are kept.

**Parameters**

- **`path`** : `path-like` — Optical image file.
- **`mpp`** : `tuple of float` — Resolution override `(y_mpp, x_mpp)`.

**Returns**

- `LinkedOptical`

**Raises**

- `FileNotFoundError` — If `path` is not a file.

#### `Image.select_optical()` {#image-select_optical}

```python
select_optical(which: LinkRef) -> LinkedOptical
```

Make an already linked optical image the current one.

**Parameters**

- **`which`** : `(LinkedOptical, OpticalLink, str or path-like)` — The link, its id or the optical image's path.

**Returns**

- `LinkedOptical`

**Raises**

- `KeyError` — If it is not linked.

#### `Image.unlink_optical()` {#image-unlink_optical}

```python
unlink_optical(which: LinkRef | None = None) -> None
```

Remove an optical image (default: the current one) and its registration.

The next most recently selected one becomes current.

**Parameters**

- **`which`** : `(LinkedOptical, OpticalLink, str or path-like)` — The link, its id or the optical image's path.

**Raises**

- `KeyError` — If it is not linked.

### Registration {#image--registration}

#### `Image.transform` <Badge type='info' text='property' /> {#image-transform}

Type: `AffineTransform | None`

Registration of the current optical image (level-0 pixels → MSI pixels), or `None`.

#### `Image.save_transform()` {#image-save_transform}

```python
save_transform(transform: AffineTransform | None, which: LinkRef | None = None) -> None
```

Persist (or with `None`, delete) the registration of an optical image.

**Parameters**

- **`transform`** : `AffineTransform or None` — Optical level-0 pixels → MSI pixels.
- **`which`** : `(LinkedOptical, OpticalLink, str or path-like)` — The optical image registered; defaults to the current one.

**Raises**

- `KeyError` — If no optical image is linked, or `which` is not.

### Resources {#image--resources}

#### `Image.close()` {#image-close}

```python
close() -> None
```

Release the memory map and the optical image. Safe to call more than once.

## `LinkedOptical` {#linkedoptical}

```python
class LinkedOptical(image: Image, link: OpticalLink)
```

An optical image associated with an `Image`, with its registration.

Obtained from `Image.opticals`; not created directly.

**Attributes**

- **`link`** : `OpticalLink` — The stored association.
- **`path`** : `Path` — Absolute path of the optical image.

### Properties {#linkedoptical--properties}

#### `LinkedOptical.id` <Badge type='info' text='property' /> {#linkedoptical-id}

Type: `str | None`

Identifier naming the link's sidecar files.

#### `LinkedOptical.mpp` <Badge type='info' text='property' /> {#linkedoptical-mpp}

Type: `tuple[float, float] | None`

Level-0 resolution `(y_mpp, x_mpp)`: the stored override, else the file's own.

#### `LinkedOptical.transform` <Badge type='info' text='property' /> {#linkedoptical-transform}

Type: `AffineTransform | None`

Registration, optical level-0 pixels → MSI pixels, or `None`.

### Methods {#linkedoptical--methods}

#### `LinkedOptical.open()` {#linkedoptical-open}

```python
open() -> OpticalImage
```

Return the optical image, opened on first use and closed with the `Image`.

## `PixelSelection` {#pixelselection}

```python
class PixelSelection(image: Image, indices: np.ndarray)
```

A subset of the pixels of one image.

**Attributes**

- **`image`** : `Image` — The image the pixels belong to.
- **`indices`** : `ndarray of int64, shape (k,)` — Spectrum indices (rows of `Image.binned`).

### Properties {#pixelselection--properties}

#### `PixelSelection.coords` <Badge type='info' text='property' /> {#pixelselection-coords}

Type: `np.ndarray`

`(y, x)` positions of the selected pixels, shape `(k, 2)`.

### Methods {#pixelselection--methods}

#### `PixelSelection.binned()` {#pixelselection-binned}

```python
binned(
    width: float = 1.0,
    mz_range: tuple[float, float] | None = None,
    *,
    out: np.ndarray | None = None,
    progress: Progress | None = None,
) -> np.ndarray
```

Binned spectra of the selected pixels; see `Image.binned`.

**Parameters**

- **`width`** : `float` — As for `Image.binned`.
- **`mz_range`** : `float` — As for `Image.binned`.
- **`out`** : `float` — As for `Image.binned`.
- **`progress`** : `float` — As for `Image.binned`.

**Returns**

- `ndarray of float32, shape (k, n_bins)` — Row `j` belongs to `indices[j]`.

## Functions {#functions}

### `find_ibd()` {#find_ibd .ignore-header}

```python
find_ibd(imzml: str | os.PathLike) -> Path
```

Locate the `.ibd` file that belongs to an imzML file.

**Parameters**

- **`imzml`** : `path-like` — Path to the `.imzML` file.

**Returns**

- `Path` — Sibling file with the same stem and an `.ibd` suffix (any case).

**Raises**

- `FileNotFoundError` — If no such file exists.
