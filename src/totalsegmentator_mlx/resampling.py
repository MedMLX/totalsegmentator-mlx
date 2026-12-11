"""Volume resampling in voxel (x, y, z) order with SciPy nearest boundaries."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib import import_module
from typing import Literal, Protocol, cast

import numpy as np
from medmlx_core.metal_resample import nearest_labels as gather_labels
from medmlx_core.volume_workspace import VolumeWorkspace
from numpy.typing import NDArray

_CUBIC_WORKERS = min(16, os.cpu_count() or 1)
# Reserve at most 1/64 of physical memory for resident coefficients, capped at 2 GiB.
_CUBIC_FULL_LIMIT_BYTES = min(2**31, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 64)
_CUBIC_STRIP_BYTES = 2 * 1024 * 1024
_CUBIC_SLAB_BYTES = 256 * 1024 * 1024


class SplineFilter(Protocol):
    """Declare the SciPy line filter that produces cubic spline coefficients."""

    def __call__(
        self,
        input: NDArray[np.float64],
        order: Literal[3],
        *,
        axis: int,
        output: NDArray[np.float64],
        mode: Literal["nearest"],
    ) -> NDArray[np.float64]:
        """Filter float64 input along one axis into the supplied output."""
        ...


class CoordinateSampler(Protocol):
    """Declare the SciPy sampler that evaluates cubic spline coefficients."""

    def __call__(
        self,
        input: NDArray[np.float64],
        coordinates: NDArray[np.float64],
        *,
        output: NDArray[np.float64],
        order: Literal[3],
        mode: Literal["nearest"],
        prefilter: Literal[False],
    ) -> NDArray[np.float64]:
        """Sample float64 spline coefficients at the supplied coordinates."""
        ...


def cubic_zoom(values: NDArray[np.float64], factors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Match nearest-boundary SciPy cubic zoom on an (x, y, z) grid.

    Filter complete lines in SciPy's axis order. A finite halo can change
    the last bits of the recursive filter and hence the int32 CT truncation.
    Replicate the edges of each axis just before its filter. Replication
    commutes with filtering independent lines along the preceding axes.
    """
    shape = tuple(round(size * factor) for size, factor in zip(values.shape, factors, strict=True))
    output = np.empty(shape, dtype=np.float64)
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
    scipy = import_module("scipy.ndimage")
    filter_line = cast(SplineFilter, scipy.spline_filter1d)
    sample = cast(CoordinateSampler, scipy.map_coordinates)
    padding = 12  # SciPy's nearest-boundary prefilter extension.
    nx, ny, nz = values.shape
    # Only the four-tap stencil from -1 through nx + 1 is needed after filtering X.
    grid = (nx + 3, ny + 2 * padding, nz + 2 * padding)
    size = math.prod(grid) * 8
    strip_rows = max(1, _CUBIC_STRIP_BYTES // ((nx + 2 * padding) * nz * 8))
    chunk = min(8, max(1, _CUBIC_SLAB_BYTES // (_CUBIC_WORKERS * 24 * shape[1] * shape[2])))
    # Subtract the discarded X planes only after computing the global padded coordinates.
    x = (np.arange(shape[0], dtype=np.float64) * scale[0] + padding) - (padding - 1)
    y = np.arange(shape[1], dtype=np.float64) * scale[1] + padding
    z = np.arange(shape[2], dtype=np.float64) * scale[2] + padding

    storage = VolumeWorkspace() if size > _CUBIC_FULL_LIMIT_BYTES else nullcontext()
    with storage as workspace, ThreadPoolExecutor(max_workers=_CUBIC_WORKERS) as pool:
        coefficients = (
            np.empty(grid, dtype=np.float64) if workspace is None
            else np.asarray(workspace.empty(grid, np.float64), dtype=np.float64)
        )

        def filter_x(lower: int) -> None:
            """Filter complete X lines in a small strip of source rows."""
            upper = min(lower + strip_rows, ny)
            strip = np.empty((nx + 2 * padding, upper - lower, nz), dtype=np.float64)
            strip[padding:-padding] = values[:, lower:upper]
            strip[:padding] = strip[padding : padding + 1]
            strip[-padding:] = strip[-padding - 1 : -padding]
            filter_line(strip, 3, axis=0, output=strip, mode="nearest")
            coefficients[:, padding + lower : padding + upper, padding:-padding] = strip[
                padding - 1 : padding + nx + 2
            ]

        def filter_plane(index: int) -> None:
            """Finish both remaining axes while this plane is still local to one worker."""
            plane = coefficients[index]
            interior = plane[:, padding:-padding]
            interior[:padding] = interior[padding : padding + 1]
            interior[-padding:] = interior[-padding - 1 : -padding]
            filter_line(interior, 3, axis=0, output=interior, mode="nearest")
            plane[:, :padding] = plane[:, padding : padding + 1]
            plane[:, -padding:] = plane[:, -padding - 1 : -padding]
            filter_line(plane, 3, axis=1, output=plane, mode="nearest")

        def sample_slab(lower: int) -> None:
            """Sample disjoint output planes from the shared coefficient grid."""
            upper = min(lower + chunk, shape[0])
            coordinates = np.empty((3, upper - lower, shape[1], shape[2]), dtype=np.float64)
            coordinates[0] = x[lower:upper, None, None]
            coordinates[1] = y[None, :, None]
            coordinates[2] = z[None, None, :]
            sample(
                coefficients, coordinates, output=output[lower:upper],
                order=3, mode="nearest", prefilter=False,
            )

        list(pool.map(filter_x, range(0, ny, strip_rows)))
        list(pool.map(filter_plane, range(grid[0])))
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
