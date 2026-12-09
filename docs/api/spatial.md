# Transforms

`imzdesk.spatial`

Spatial transforms between image frames.

## `AffineTransform` {#affinetransform}

```python
class AffineTransform(matrix: np.typing.ArrayLike | None = None)
```

A 2D affine transform acting on `(y, x)` points.

The transform is stored as a 3×3 homogeneous matrix `M` so that
`[y', x', 1]ᵀ = M · [y, x, 1]ᵀ`. Instances are immutable.

**Parameters**

- **`matrix`** : `array-like of shape (3, 3)` — Homogeneous matrix. Defaults to the identity.

**Raises**

- `ValueError` — If the matrix is not 3×3 with last row `[0, 0, 1]` or is singular.

**Examples**

```python
>>> t = AffineTransform.from_params(translation=(10, 5), scale=2)
>>> t.apply([1.0, 1.0])
array([12.,  7.])
>>> t.inverse().apply([12.0, 7.0])
array([1., 1.])
```

### Methods {#affinetransform--methods}

#### `AffineTransform.from_params()` <Badge type='info' text='classmethod' /> {#affinetransform-from_params}

```python
from_params(
    *,
    translation: tuple[float, float] = (0.0, 0.0),
    rotation: float = 0.0,
    scale: float | tuple[float, float] = 1.0,
) -> AffineTransform
```

Build a transform from translation, rotation and scale.

The result scales first, then rotates, then translates.

**Parameters**

- **`translation`** : `tuple of float` — `(ty, tx)`.
- **`rotation`** : `float` — Counter-clockwise rotation in radians, as seen with y pointing down.
- **`scale`** : `float or tuple of float` — Isotropic scale or `(sy, sx)`.

**Returns**

- `AffineTransform`

#### `AffineTransform.apply()` {#affinetransform-apply}

```python
apply(points: np.typing.ArrayLike) -> np.ndarray
```

Map points through the transform.

**Parameters**

- **`points`** : `array-like of shape (n, 2) or (2,)` — `(y, x)` points.

**Returns**

- `ndarray of float64` — Mapped points, same shape as the input.

#### `AffineTransform.inverse()` {#affinetransform-inverse}

```python
inverse() -> AffineTransform
```

Return the inverse transform.

**Returns**

- `AffineTransform`

#### `AffineTransform.compose()` {#affinetransform-compose}

```python
compose(other: AffineTransform) -> AffineTransform
```

Return the transform that applies `other` first, then `self`.

`a.compose(b)` is also written `a @ b`.

**Parameters**

- **`other`** : `AffineTransform` — Transform applied first.

**Returns**

- `AffineTransform`

#### `AffineTransform.save()` {#affinetransform-save}

```python
save(path: str | os.PathLike) -> None
```

Atomically save the matrix as `.npy`.

**Parameters**

- **`path`** : `path-like` — Destination.

#### `AffineTransform.load()` <Badge type='info' text='classmethod' /> {#affinetransform-load}

```python
load(path: str | os.PathLike) -> AffineTransform
```

Load a matrix saved with `save`.

**Parameters**

- **`path`** : `path-like` — Source `.npy` file.

**Returns**

- `AffineTransform`
