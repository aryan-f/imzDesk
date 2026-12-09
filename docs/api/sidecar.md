# Sidecar files

`imzdesk.sidecar`

Human-readable sidecar files stored next to images.

For an image `<dir>/<stem>.imzML`, everything imzDesk persists lives in
`<dir>/.imzDesk/` and is named after the stem (see `SidecarPaths`).
YAML files are UTF-8 and validated with pydantic; arrays are `.npy`. All
writes are atomic, so a crash never leaves a half-written file. Every YAML
file records the `SIDECAR_FORMAT` it was written in.

## `Crop` {#crop}

```python
class Crop(*,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
)  # bases: BaseModel
```

Rectangle of an image that is shown and modelled; the imzML is never changed.

Stored in `<stem>.crop.yaml`. Bounds are half-open pixel indices: rows
`y0 <= y < y1` and columns `x0 <= x < x1`.

**Attributes**

- **`y0, x0`** : `int` — First row and column inside the crop.
- **`y1, x1`** : `int` — One past the last row and column.

### Properties {#crop--properties}

#### `Crop.shape` <Badge type='info' text='property' /> {#crop-shape}

Type: `tuple[int, int]`

`(height, width)` of the crop.

#### `Crop.slices` <Badge type='info' text='property' /> {#crop-slices}

Type: `tuple[slice, slice]`

Index a `(h, w, ...)` raster with `raster[crop.slices]`.

## `ImageMetadata` {#imagemetadata}

```python
class ImageMetadata(*,
    subject_id: str = '',
    fields: dict[str, str] = ...,
)  # bases: BaseModel
```

User-editable metadata of one image.

Stored in `<stem>.metadata.yaml`.

**Attributes**

- **`subject_id`** : `str` — Subject (patient, animal, …) the sample came from, used e.g. for subject-disjoint train/test splits. Empty when unknown.
- **`fields`** : `dict of str to str` — Arbitrary additional key/value pairs, in insertion order.

## `LabelClass` {#labelclass}

```python
class LabelClass(*,
    id: int,
    name: str,
    color: str = '#808080',
)  # bases: BaseModel
```

A segmentation class.

Value `BACKGROUND` (`0`) is always the *Background* class, and no
other class may be called that; `UNLABELED` (`255`) marks pixels
without a class and is never a class.

**Attributes**

- **`id`** : `int` — Value stored in the label raster, `0`–`254`.
- **`name`** : `str` — Display name.
- **`color`** : `str` — Hex colour, `#rrggbb`.

### Methods {#labelclass--methods}

#### `LabelClass.background()` <Badge type='info' text='classmethod' /> {#labelclass-background}

```python
background(color: str = BACKGROUND_COLOR) -> LabelClass
```

Return the *Background* class.

## `LabelSet` {#labelset}

```python
class LabelSet(*,
    classes: list[LabelClass] = ...,
)  # bases: BaseModel
```

The classes used by one image's label raster.

Stored in `<stem>.labels.yaml` next to `<stem>.labels.npy`, so an
annotated image is self-describing. *Background* is always one of them
(added first when missing).

**Attributes**

- **`classes`** : `list of LabelClass` — Classes with unique ids.

### Methods {#labelset--methods}

#### `LabelSet.names()` {#labelset-names}

```python
names() -> dict[int, str]
```

Map class ids to names.

**Returns**

- `dict of int to str`

## `OpticalLink` {#opticallink}

```python
class OpticalLink(*,
    path: str,
    mpp: tuple[float, float] | None = None,
    id: str | None = None,
)  # bases: BaseModel
```

Association of an image with one optical image.

**Attributes**

- **`path`** : `str` — Location of the optical image, relative to the imzML's directory when possible, POSIX-style.
- **`mpp`** : `tuple of float or None` — Resolution override `(y_mpp, x_mpp)` for optical images that do not declare one.
- **`id`** : `str or None` — Short identifier naming the link's own sidecar files, such as its registration `<stem>.<id>.registration.npy`. Links stored by imzDesk before images could have several optical images have none; their files keep the plain names (`<stem>.registration.npy`).

### Properties {#opticallink--properties}

#### `OpticalLink.sidecar_prefix` <Badge type='info' text='property' /> {#opticallink-sidecar_prefix}

Type: `str`

`"<id>."`, or `""` for a link without an id.

## `OpticalLinks` {#opticallinks}

```python
class OpticalLinks(*,
    links: list[OpticalLink] = ...,
)  # bases: BaseModel
```

The optical images associated with one image.

Stored in `<stem>.optical.yaml`. A file holding a single
`OpticalLink` (as written by earlier versions) reads as a list of
one.

**Attributes**

- **`links`** : `list of OpticalLink` — Most recently selected first: `links[0]` is the optical image shown with the MSI.

## `SidecarFormatError` {#sidecarformaterror}

```python
class SidecarFormatError()  # bases: ValueError
```

A sidecar was written in a newer format than this version of imzDesk reads.

## `SidecarPaths` {#sidecarpaths}

```python
class SidecarPaths(image_path: str | os.PathLike)
```

Locations of the sidecar files of one image.

For an image `<dir>/<stem>.imzML` every sidecar is
`<dir>/.imzDesk/<stem>.<suffix>`.

**Parameters**

- **`image_path`** : `path-like` — Path to the `.imzML` file. It is not resolved, so a symlinked image keeps its sidecars next to the link.

**Attributes**

- **`image`** : `Path` — Absolute path of the image.
- **`stem`** : `str` — File stem of the image.
- **`directory`** : `Path` — The `.imzDesk` directory.

### Properties {#sidecarpaths--properties}

#### `SidecarPaths.metadata` <Badge type='info' text='property' /> {#sidecarpaths-metadata}

Type: `Path`

`<stem>.metadata.yaml`: `ImageMetadata`.

#### `SidecarPaths.crop` <Badge type='info' text='property' /> {#sidecarpaths-crop}

Type: `Path`

`<stem>.crop.yaml`: `Crop`.

#### `SidecarPaths.optical` <Badge type='info' text='property' /> {#sidecarpaths-optical}

Type: `Path`

`<stem>.optical.yaml`: `OpticalLinks`.

#### `SidecarPaths.labels` <Badge type='info' text='property' /> {#sidecarpaths-labels}

Type: `Path`

`<stem>.labels.npy`: `(h, w)` uint8 ids, `0` = Background, `255` = unlabeled.

#### `SidecarPaths.label_classes` <Badge type='info' text='property' /> {#sidecarpaths-label_classes}

Type: `Path`

`<stem>.labels.yaml`: `LabelSet`.

### Methods {#sidecarpaths--methods}

#### `SidecarPaths.file()` {#sidecarpaths-file}

```python
file(suffix: str) -> Path
```

Path of the sidecar `<stem>.<suffix>`.

Applications can use this to store their own files alongside the ones
defined here.

**Parameters**

- **`suffix`** : `str` — Everything after the stem, e.g. `"landmarks.yaml"`.

**Returns**

- `Path`

#### `SidecarPaths.registration()` {#sidecarpaths-registration}

```python
registration(link: OpticalLink) -> Path
```

`<stem>.<id>.registration.npy`: 3×3 affine, optical level-0 px → MSI px.

**Parameters**

- **`link`** : `OpticalLink` — The optical image registered. A link without an id uses `<stem>.registration.npy`.

**Returns**

- `Path`

## Functions {#functions}

### `atomic_write()` {#atomic_write .ignore-header}

```python
atomic_write(path: str | os.PathLike, write: Callable[[Path], None]) -> None
```

Write a file atomically.

`write` receives a temporary path in the same directory; once it returns,
the temporary file replaces `path` in a single rename. Readers therefore
never observe a half-written file. Missing parent directories are created.

**Parameters**

- **`path`** : `path-like` — Final destination.
- **`write`** : `callable` — Called with the temporary path to write to.

### `check_format()` {#check_format .ignore-header}

```python
check_format(version: object, path: str | os.PathLike) -> None
```

Raise `SidecarFormatError` unless `version` is a format this version reads.

**Parameters**

- **`version`** : `object` — The `format:` value of a sidecar.
- **`path`** : `path-like` — The sidecar, for the error message.

### `load_yaml()` {#load_yaml .ignore-header}

```python
load_yaml(model: type[M], path: str | os.PathLike) -> M
```

Read and validate a YAML file, returning defaults if it does not exist.

**Parameters**

- **`model`** : `type of pydantic.BaseModel` — Model class to validate against. Must be constructible without arguments when the file may be missing.
- **`path`** : `path-like` — Source file.

**Returns**

- `pydantic.BaseModel` — An instance of `model`.

**Raises**

- `SidecarFormatError` — If the file was written in a newer format than `SIDECAR_FORMAT`.

### `save_array()` {#save_array .ignore-header}

```python
save_array(arr: np.typing.ArrayLike, path: str | os.PathLike) -> None
```

Atomically write an array as `.npy`.

**Parameters**

- **`arr`** : `array-like` — Array to write.
- **`path`** : `path-like` — Destination.

### `save_yaml()` {#save_yaml .ignore-header}

```python
save_yaml(model: BaseModel, path: str | os.PathLike) -> None
```

Atomically write a pydantic model as UTF-8 YAML.

The file starts with `format:` `SIDECAR_FORMAT`.

**Parameters**

- **`model`** : `pydantic.BaseModel` — Model to write.
- **`path`** : `path-like` — Destination.

## Constants {#constants}

### `BACKGROUND` {#background .ignore-header}

Value: `0`

Label value of the *Background* class, which every label set has.

### `BACKGROUND_NAME` {#background_name .ignore-header}

Value: `'Background'`

Name of the class with label value `BACKGROUND`.

### `SIDECAR_DIR` {#sidecar_dir .ignore-header}

Value: `'.imzDesk'`

Name of the hidden directory that holds sidecar files, next to the images.

### `SIDECAR_FORMAT` {#sidecar_format .ignore-header}

Value: `1`

Format version written as `format:` at the top of every YAML sidecar.

It changes only when a change would mislead readers of the current format,
together with the major version of imzDesk. Files without the field were
written before it existed and read as format 1.

### `UNLABELED` {#unlabeled .ignore-header}

Value: `255`

Label value of pixels without a class.
