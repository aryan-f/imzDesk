# Low-level imzML reading

`imzdesk.imzml`

Low-level imzML reading: a streaming XML parser and a memory-mapped `.ibd` reader.

Most users want `imzdesk.Image`, which combines both. These pieces are
public for code that needs direct access to the raw spectra, e.g. custom
single-pass computations over `IbdReader.iter_chunks`.

## `IbdReader` {#ibdreader}

```python
class IbdReader(path: str | os.PathLike, index: ImzMLIndex)
```

Read spectra from an `.ibd` file through a read-only memory map.

Nothing is loaded eagerly; the operating system pages data in on demand,
so files far larger than memory can be read.

**Parameters**

- **`path`** : `path-like` — Path to the `.ibd` file.
- **`index`** : `ImzMLIndex` — Index parsed from the matching imzML file.

**Raises**

- `ImzMLError` — If an array referenced by the index lies beyond the end of the file.

### Properties {#ibdreader--properties}

#### `IbdReader.shared_mz` <Badge type='info' text='property' /> {#ibdreader-shared_mz}

Type: `np.ndarray | None`

The common m/z axis in continuous mode, otherwise `None`.

### Methods {#ibdreader--methods}

#### `IbdReader.mz()` {#ibdreader-mz}

```python
mz(i: int) -> np.ndarray
```

Return the m/z array of spectrum `i` as a read-only view.

**Parameters**

- **`i`** : `int` — Spectrum index.

**Returns**

- `ndarray`

#### `IbdReader.intensities()` {#ibdreader-intensities}

```python
intensities(i: int) -> np.ndarray
```

Return the intensity array of spectrum `i` as a read-only view.

**Parameters**

- **`i`** : `int` — Spectrum index.

**Returns**

- `ndarray`

#### `IbdReader.intensity_matrix()` {#ibdreader-intensity_matrix}

```python
intensity_matrix() -> np.ndarray | None
```

Return all intensities as a zero-copy `(n, k)` view, if possible.

This works for continuous-mode files whose intensity arrays have equal
length and are laid out at a constant stride, which is how virtually
every writer stores them.

**Returns**

- `ndarray of shape (n_spectra, n_channels) or None` — `None` when the layout does not allow a strided view.

#### `IbdReader.iter_chunks()` {#ibdreader-iter_chunks}

```python
iter_chunks(
    indices: np.ndarray | None = None,
    *,
    max_bytes: int = 256 << 20,
) -> Iterator[SpectrumChunk]
```

Iterate over spectra in batches, in on-disk order.

Reading in file order keeps access sequential, which matters on
spinning disks and network file systems.

**Parameters**

- **`indices`** : `array-like of int` — Spectra to read. Defaults to all spectra.
- **`max_bytes`** : `int` — Upper bound on the raw bytes read per chunk (at least one spectrum is always returned).

**Yields**

- `SpectrumChunk`

#### `IbdReader.close()` {#ibdreader-close}

```python
close() -> None
```

Release the memory map.

## `ImzMLError` {#imzmlerror}

```python
class ImzMLError()  # bases: ValueError
```

Raised when an imzML file is malformed or uses an unsupported feature.

## `ImzMLIndex` {#imzmlindex}

```python
class ImzMLIndex(
    mode: Literal['continuous', 'processed'],
    spectrum_type: Literal['profile', 'centroid', 'unknown'],
    shape: tuple[int, int],
    mpp: tuple[float, float] | None,
    uuid: str,
    coords: np.ndarray,
    mz_offset: np.ndarray,
    mz_length: np.ndarray,
    int_offset: np.ndarray,
    int_length: np.ndarray,
    mz_dtype: str,
    int_dtype: str,
    tic: np.ndarray | None = None,
    mz_min: np.ndarray | None = None,
    mz_max: np.ndarray | None = None,
    _version: int = 1,
)
```

Flat, array-based description of every spectrum in an imzML file.

**Attributes**

- **`mode`** : `{'continuous', 'processed'}` — Storage mode. In continuous mode every spectrum shares one m/z array.
- **`spectrum_type`** : `{'profile', 'centroid', 'unknown'}` — Whether spectra are profile or centroided.
- **`shape`** : `tuple of int` — Raster shape `(height, width)`.
- **`mpp`** : `tuple of float or None` — Pixel size in microns, `(y_mpp, x_mpp)`, if the file declares it.
- **`uuid`** : `str` — The UUID that pairs the imzML with its `.ibd`.
- **`coords`** : `ndarray of int32, shape (n, 2)` — Zero-based `(y, x)` raster position of each spectrum.
- **`mz_offset, mz_length, int_offset, int_length`** : `ndarray of int64, shape (n,)` — Byte offset into the `.ibd` and element count of each m/z and intensity array.
- **`mz_dtype, int_dtype`** : `str` — Little-endian numpy dtype strings of the binary arrays.
- **`tic`** : `ndarray of float64, shape (n,), or None` — Per-spectrum total ion current, when every spectrum declares one.
- **`mz_min, mz_max`** : `ndarray of float64, shape (n,), or None` — Per-spectrum lowest/highest observed m/z, when declared.

### Properties {#imzmlindex--properties}

#### `ImzMLIndex.n_spectra` <Badge type='info' text='property' /> {#imzmlindex-n_spectra}

Type: `int`

Number of spectra.

### Methods {#imzmlindex--methods}

#### `ImzMLIndex.save()` {#imzmlindex-save}

```python
save(path: str | os.PathLike) -> None
```

Write the index to `path` as an uncompressed `.npz` archive.

**Parameters**

- **`path`** : `path-like` — Destination file. Use a name ending in `.npz`.

#### `ImzMLIndex.load()` <Badge type='info' text='classmethod' /> {#imzmlindex-load}

```python
load(path: str | os.PathLike) -> ImzMLIndex
```

Read an index written by `save`.

**Parameters**

- **`path`** : `path-like` — The `.npz` archive.

**Returns**

- `ImzMLIndex`

## `SpectrumChunk` {#spectrumchunk}

```python
class SpectrumChunk(
    indices: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    starts: np.ndarray,
)
```

A batch of consecutive spectra, flattened for vectorised processing.

**Attributes**

- **`indices`** : `ndarray of int64, shape (k,)` — Spectrum indices contained in this chunk.
- **`mz`** : `(ndarray, shape(m))` — Concatenated m/z values of all spectra in the chunk.
- **`intensity`** : `(ndarray, shape(m))` — Concatenated intensities, aligned with `mz`.
- **`starts`** : `ndarray of int64, shape (k,)` — Start of each spectrum within `mz` / `intensity`.

### Properties {#spectrumchunk--properties}

#### `SpectrumChunk.rows` <Badge type='info' text='property' /> {#spectrumchunk-rows}

Type: `np.ndarray`

Chunk-local row number of every element, shape `(m,)`.

## Functions {#functions}

### `parse_imzml()` {#parse_imzml .ignore-header}

```python
parse_imzml(path: str | os.PathLike, *, chunk_size: int = 1 << 22) -> ImzMLIndex
```

Parse an imzML file into an `ImzMLIndex`.

**Parameters**

- **`path`** : `path-like` — Path to the `.imzML` file.
- **`chunk_size`** : `int` — Number of bytes fed to the parser per read.

**Returns**

- `ImzMLIndex` — The parsed index. Coordinates are zero-based `(y, x)`.

**Raises**

- `ImzMLError` — If the file is malformed, compressed, or lacks required parameters.

**Notes**

imzML positions are one-based; they are converted by subtracting one.
The raster shape is the larger of the declared `max count of pixels` and
the extent of the coordinates actually present. Pixel size is read from
`pixel size (x)` / `pixel size y`; when only one is present the pixels
are assumed square.
