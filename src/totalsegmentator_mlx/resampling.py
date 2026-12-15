"""Volume resampling in voxel (x, y, z) order with SciPy nearest boundaries."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from typing import Literal, Protocol, cast, overload

import numpy as np
from medmlx_core.metal_resample import nearest_labels as gather_labels
from numpy.typing import NDArray

_LINEAR_WORKERS = min(16, os.cpu_count() or 1)
_LINEAR_SLAB_BYTES = 256 * 1024 * 1024


class CoordinateSampler(Protocol):
    """Declare the SciPy sampler that interpolates float64 values at coordinates."""

    def __call__(
        self,
        input: NDArray[np.float64],
        coordinates: NDArray[np.float64],
        *,
        output: NDArray[np.float64],
        order: Literal[1],
        mode: Literal["nearest"],
        prefilter: Literal[False],
    ) -> NDArray[np.float64]:
        """Sample float64 values at the supplied coordinates."""
        ...


@overload
def linear_zoom(
    values: NDArray[np.integer | np.floating], factors: NDArray[np.float64], *,
    truncate: Literal[False] = False,
) -> NDArray[np.float64]: ...


@overload
def linear_zoom(
    values: NDArray[np.integer | np.floating], factors: NDArray[np.float64], *,
    truncate: Literal[True],
) -> NDArray[np.int32]: ...


def linear_zoom(
    values: NDArray[np.integer | np.floating], factors: NDArray[np.float64], *,
    truncate: bool = False,
) -> NDArray[np.float64] | NDArray[np.int32]:
    """Match nearest-boundary SciPy linear zoom (``order=1``) on an (x, y, z) grid.

    Each worker widens only the source planes its output slab reads to float64, as
    upstream's ``get_fdata`` does for the whole volume, and samples them with SciPy's
    endpoint-aligned coordinates. Shifting a coordinate by its slab's first integer
    plane is exact, so every sample matches SciPy's ``zoom``. With ``truncate``, cast
    completed float64 samples to int32 one slab at a time.
    """
    shape = tuple(round(size * factor) for size, factor in zip(values.shape, factors, strict=True))
    output = np.empty(shape, dtype=np.int32) if truncate else np.empty(shape, dtype=np.float64)
    if np.all(factors == 1):
        output[...] = values
        return output
    if not output.size:
        return output

    scale = np.divide(
        np.asarray(values.shape) - 1,
        np.asarray(shape) - 1,
        out=np.ones(3, dtype=np.float64),
        where=np.asarray(shape) != 1,
    )
    sample = cast(CoordinateSampler, import_module("scipy.ndimage").map_coordinates)
    nx, ny, nz = values.shape
    x = np.arange(shape[0], dtype=np.float64) * scale[0]
    y = np.arange(shape[1], dtype=np.float64) * scale[1]
    z = np.arange(shape[2], dtype=np.float64) * scale[2]
    # Per output plane: float64 coordinates and samples, plus the source planes it reads,
    # one more than the scale because each sample also reads the next plane.
    plane_bytes = 32 * shape[1] * shape[2] + 8 * (math.ceil(scale[0]) + 1) * ny * nz
    chunk = min(8, max(1, _LINEAR_SLAB_BYTES // (_LINEAR_WORKERS * plane_bytes)))

    def sample_slab(lower: int) -> None:
        """Sample disjoint output planes from the source planes they span."""
        upper = min(lower + chunk, shape[0])
        first = math.floor(x[lower])
        last = min(math.floor(x[upper - 1]) + 1, nx - 1)
        source = np.asarray(values[first : last + 1], dtype=np.float64)
        coordinates = np.empty((3, upper - lower, shape[1], shape[2]), dtype=np.float64)
        coordinates[0] = x[lower:upper, None, None] - first
        coordinates[1] = y[None, :, None]
        coordinates[2] = z[None, None, :]
        # SciPy rounds integer outputs. Truncate only after sampling in float64.
        samples = (
            np.empty(coordinates.shape[1:], dtype=np.float64)
            if truncate else cast(NDArray[np.float64], output[lower:upper])
        )
        sample(source, coordinates, output=samples, order=1, mode="nearest", prefilter=False)
        if truncate:
            output[lower:upper] = samples

    with ThreadPoolExecutor(max_workers=_LINEAR_WORKERS) as pool:
        list(pool.map(sample_slab, range(0, shape[0], chunk)))
    return output


def nearest_labels(
    labels: NDArray[np.uint8],
    factors: NDArray[np.float64],
    transform: NDArray[np.float64] | None = None,
) -> NDArray[np.uint8]:
    """Gather uint8 labels on the target grid in Fortran order for NIfTI writing.

    Use SciPy's endpoint-aligned order-zero coordinates, including half-coordinate
    ties. The optional NiBabel transform maps each resized input axis to an output
    axis and specifies its direction. Apply both operations in disjoint output slabs.
    """
    shape = tuple(round(size * factor) for size, factor in zip(labels.shape, factors, strict=True))
    if transform is None and shape == labels.shape:
        return labels.copy(order="F")
    indices: list[NDArray[np.intp]] = []
    for source, target in zip(labels.shape, shape, strict=True):
        scale = (source - 1) / (target - 1) if target != 1 else 1.0
        indices.append(np.floor(np.arange(target, dtype=np.float64) * scale + 0.5).astype(np.intp))
    axes = [0, 1, 2]
    vectors = list(indices)
    if transform is not None:
        for axis, (target, flip) in enumerate(transform):
            axes[int(target)] = axis
            vectors[int(target)] = indices[axis][::-1] if flip == -1 else indices[axis]
    return gather_labels(labels.transpose(*axes[::-1]), vectors[::-1]).T
