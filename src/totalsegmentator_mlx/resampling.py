"""Volume resampling in voxel (x, y, z) order with SciPy nearest boundaries."""

import os
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import pairwise
from typing import Literal, Protocol, cast

import numpy as np
from medmlx_core.metal_resample import nearest_labels as gather_labels
from numpy.typing import NDArray

_CUBIC_WORKERS = min(16, os.cpu_count() or 1)
_CUBIC_FULL_LIMIT_BYTES = 384 * 1024 * 1024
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
    """Match SciPy's 3D cubic zoom with up to sixteen CPU workers.

    Filter full independent lines in SciPy's axis order using float64 spline
    coefficients. Output slabs sample global coordinates; splitting the input
    would change the cubic boundary conditions. ``values`` and ``factors`` are in voxel
    (x, y, z) order; each output extent is ``round(size * factor)``.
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
    # SciPy nearest-boundary cubic zoom extends every input axis by twelve voxels.
    padding, halo, workers = 12, 40, _CUBIC_WORKERS
    # Limit concurrent coordinate buffers to the original eight slabs of eight planes.
    slab_depth = min(8, max(1, 64 // workers))
    plane_bytes = (values.shape[1] + 2 * padding) * (values.shape[2] + 2 * padding) * 8
    full_bytes = (values.shape[0] + 2 * padding) * plane_bytes
    # Bound working coefficient buffer to _CUBIC_SLAB_BYTES on large volumes.
    if full_bytes <= _CUBIC_FULL_LIMIT_BYTES:
        out_slab = shape[0]
    else:
        req_planes = max(32, _CUBIC_SLAB_BYTES // max(plane_bytes, 1))
        out_slab = max(16, int((req_planes - 4) / max(float(scale[0]), 1e-9)))
        if out_slab >= shape[0]:
            out_slab = shape[0]

    coordinates_y = np.arange(shape[1], dtype=np.float64) * scale[1] + padding
    coordinates_z = np.arange(shape[2], dtype=np.float64) * scale[2] + padding

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for out_lo in range(0, shape[0], out_slab):
            out_hi = min(out_lo + out_slab, shape[0])
            if out_lo == 0 and out_hi == shape[0]:
                coefficients = np.pad(values, padding, mode="edge").astype(np.float64, copy=False)
                for axis in range(3):
                    split_axis = 1 if axis == 0 else 0
                    edges = [
                        int(value)
                        for value in np.linspace(
                            0, coefficients.shape[split_axis], workers + 1, dtype=int
                        )
                    ]

                    def filter_slab(
                        bounds: tuple[int, int],
                        *,
                        axis: int = axis,
                        split_axis: int = split_axis,
                        coefficients: NDArray[np.float64] = coefficients,
                    ) -> None:
                        """Filter a disjoint coefficient slab along the current axis."""
                        lower, upper = bounds
                        if lower == upper:
                            return
                        selection = [slice(None)] * 3
                        selection[split_axis] = slice(lower, upper)
                        view = coefficients[tuple(selection)]
                        filter_line(view, 3, axis=axis, output=view, mode="nearest")

                    list(pool.map(filter_slab, pairwise(edges)))
                x_shift = 0
            else:
                req_lo = max(0, int(np.floor(out_lo * scale[0] + padding)) - padding - 1)
                req_hi = min(
                    values.shape[0],
                    int(np.floor((out_hi - 1) * scale[0] + padding)) - padding + 3,
                )
                in_lo = max(0, req_lo - halo)
                in_hi = min(values.shape[0], req_hi + halo)
                pad_l = padding if req_lo == 0 else 0
                pad_r = padding if req_hi == values.shape[0] else 0
                nx_keep = req_hi - req_lo + pad_l + pad_r
                coefficients = np.empty(
                    (nx_keep, values.shape[1] + 2 * padding, values.shape[2] + 2 * padding),
                    dtype=np.float64,
                )
                pad_x_l = padding if in_lo == 0 else 0
                pad_x_r = padding if in_hi == values.shape[0] else 0
                keep_start = (req_lo - in_lo) + (0 if req_lo == 0 else pad_x_l)
                keep_end = keep_start + nx_keep
                nx_in = in_hi - in_lo + pad_x_l + pad_x_r
                y_chunk = max(1, (4 * 1024 * 1024) // max(nx_in * values.shape[2] * 8, 1))
                y_ranges = [
                    (y, min(y + y_chunk, values.shape[1]))
                    for y in range(0, values.shape[1], y_chunk)
                ]

                def filter_axis0(
                    bounds: tuple[int, int],
                    *,
                    in_lo: int = in_lo,
                    in_hi: int = in_hi,
                    pad_x_l: int = pad_x_l,
                    pad_x_r: int = pad_x_r,
                    keep_start: int = keep_start,
                    keep_end: int = keep_end,
                    coefficients: NDArray[np.float64] = coefficients,
                ) -> None:
                    """Filter axis 0 on a haloed Y-strip and keep only needed X planes."""
                    lower, upper = bounds
                    strip = np.pad(
                        values[in_lo:in_hi, lower:upper, :],
                        ((pad_x_l, pad_x_r), (0, 0), (0, 0)),
                        mode="edge",
                    ).astype(np.float64, copy=False)
                    filter_line(strip, 3, axis=0, output=strip, mode="nearest")
                    coefficients[
                        :, padding + lower : padding + upper, padding : padding + values.shape[2]
                    ] = strip[keep_start:keep_end]

                list(pool.map(filter_axis0, y_ranges))
                # Edge-replicate Y and Z padding after axis-0 filtering (identical to pre-padding).
                coefficients[:, :padding, padding : padding + values.shape[2]] = coefficients[
                    :, padding : padding + 1, padding : padding + values.shape[2]
                ]
                coefficients[:, -padding:, padding : padding + values.shape[2]] = coefficients[
                    :, -padding - 1 : -padding, padding : padding + values.shape[2]
                ]
                coefficients[:, :, :padding] = coefficients[:, :, padding : padding + 1]
                coefficients[:, :, -padding:] = coefficients[:, :, -padding - 1 : -padding]

                edges_x = [
                    int(value) for value in np.linspace(0, nx_keep, workers + 1, dtype=int)
                ]
                for axis in (1, 2):

                    def filter_yz(
                        bounds: tuple[int, int],
                        *,
                        axis: int = axis,
                        coefficients: NDArray[np.float64] = coefficients,
                    ) -> None:
                        """Filter retained X planes along Y or Z."""
                        lower, upper = bounds
                        if lower == upper:
                            return
                        view = coefficients[lower:upper]
                        filter_line(view, 3, axis=axis, output=view, mode="nearest")

                    list(pool.map(filter_yz, pairwise(edges_x)))
                x_shift = 0 if req_lo == 0 else req_lo + padding

            def sample_slab(
                lower: int,
                *,
                out_hi: int = out_hi,
                coefficients: NDArray[np.float64] = coefficients,
                x_shift: int = x_shift,
            ) -> None:
                """Sample global cubic coordinates for one output slab."""
                upper = min(lower + slab_depth, out_hi)
                coordinates = np.empty((3, upper - lower, shape[1], shape[2]), dtype=np.float64)
                coordinates[0] = (
                    (np.arange(lower, upper, dtype=np.float64) * scale[0] + padding) - x_shift
                )[:, None, None]
                coordinates[1] = coordinates_y[None, :, None]
                coordinates[2] = coordinates_z[None, None, :]
                sample(
                    coefficients,
                    coordinates,
                    output=output[lower:upper],
                    order=3,
                    mode="nearest",
                    prefilter=False,
                )

            list(pool.map(sample_slab, range(out_lo, out_hi, slab_depth)))
            del coefficients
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
