"""Outer CT resampling and reversible NIfTI orientation in voxel (x, y, z) order.

Volumes are 3D arrays in NIfTI storage order ``(x, y, z)``. ``canonical_ct`` reorients to
the closest RAS+ axes, ``resample_ct`` moves to an isotropic model grid (mm) and
``restore_labels`` returns labels to the source shape, orientation and affine.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.postprocess import binary_mask_slices
from medmlx_core.volumes import NiftiHeader, StoredScalar, Volume
from numpy.typing import NDArray

from totalsegmentator_mlx.imageio import spatial_affine
from totalsegmentator_mlx.resampling import linear_zoom, nearest_labels

type Labels = NDArray[np.uint8]


class _CanonicalFn(Protocol):
    def __call__(self, img: nib.Nifti1Image) -> object: ...


class _OrientationsApi(Protocol):
    def ornt_transform(
        self, start_ornt: NDArray[np.float64], end_ornt: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    def axcodes2ornt(self, axcodes: str) -> NDArray[np.float64]: ...
    def io_orientation(self, affine: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def inv_ornt_aff(
        self, ornt: NDArray[np.float64], shape: tuple[int, ...]
    ) -> NDArray[np.float64]: ...


_AS_CLOSEST_CANONICAL = cast(_CanonicalFn, import_module("nibabel.funcs").as_closest_canonical)
_ORIENTATIONS = cast(_OrientationsApi, import_module("nibabel.orientations"))


class DtypeSetter(Protocol):
    """Declare the NiBabel header method that records a NIfTI data dtype."""

    def set_data_dtype(self, datatype: object) -> None:
        """Set the data dtype recorded by a NIfTI header."""
        ...


@dataclass
class Scan:
    """Keep the admitted voxels until the last grid that needs them is prepared."""

    _volume: Volume[StoredScalar] | None

    @property
    def image(self) -> Volume[StoredScalar]:
        if self._volume is None:
            raise RuntimeError("Source scan has already been consumed")
        return self._volume

    def take(self) -> nib.Nifti1Image:
        source = load_ct(self.image)
        self._volume = None
        return source


def load_ct(volume: Volume[StoredScalar]) -> nib.Nifti1Image:
    """Wrap an admitted CT volume as a NIfTI image on its millimeter grid.

    ``read_volume`` has already checked the file (3D, finite, real, invertible affine,
    known spatial unit). Voxels keep their stored dtype and are not copied. Intensities are
    expected in Hounsfield units (not checked). A meter or micron header is rewritten in
    millimeters to match the converted affine.
    """
    image = nib.Nifti1Image(volume.data, volume.affine, cast(nib.Nifti1Header, volume.header))
    if int(volume.header["xyzt_units"]) & 0x07 in {1, 3}:
        cast(NiftiHeader, image.header).set_xyzt_units("mm")
        image.header.set_zooms(volume.zooms)
    return image


def canonical_ct(source: nib.Nifti1Image) -> nib.Nifti1Image:
    """Reorient to the closest canonical (RAS+) axes, dropping the header.

    Only the voxel array and affine are kept (axes are flipped or permuted, nothing is
    interpolated). Restore the source orientation with ``restore_labels``.
    """
    # Match upstream's header-free staging before canonical reorientation.
    clean = nib.Nifti1Image(np.asanyarray(source.dataobj), source.affine)
    canonical = _AS_CLOSEST_CANONICAL(clean)
    if not isinstance(canonical, nib.Nifti1Image):
        raise InvalidInputError("Canonical CT must remain a NIfTI-1 image")
    return canonical


def resample_ct(
    image: nib.Nifti1Image, target: float | tuple[float, float, float], *,
    preserve_float: bool = False,
) -> nib.Nifti1Image:
    """Stage voxels on the target mm grid, preserving float32 for low-range MRI.

    ``image`` is canonical with header zooms in mm. A scalar target is isotropic.
    Resampling is linear (SciPy ``zoom`` with ``order=1``, nearest boundary) in float64,
    upstream's default since TotalSegmentator 2.16. Results are truncated toward zero
    to int32 unless ``preserve_float`` requests float32. At the target spacing the
    values are only cast. Raises ``InvalidInputError`` if the field
    of view is smaller than one model voxel. The input validator does not check that
    intensities fit in int32 before conversion.
    """
    spacing = np.asarray(image.header.get_zooms(), dtype=np.float64)
    factors = spacing / target
    shape = np.rint(np.asarray(image.shape) * factors)
    if np.any(shape < 1):
        raise InvalidInputError(f"CT field of view is too small for the {target} mm model grid")
    # The CT pipeline compares spacing exactly. Per-axis subtask grids allow
    # the rounding of decimal spacings in float32 NIfTI headers.
    tolerance = 1e-6 if isinstance(target, tuple) else 0.0
    if np.allclose(spacing, target, rtol=0.0, atol=tolerance):
        values = np.asanyarray(image.dataobj).astype(np.float32 if preserve_float else np.int32)
    elif preserve_float:
        values = linear_zoom(np.asanyarray(image.dataobj), factors).astype(np.float32)
    else:
        # linear_zoom widens each source slab to float64 itself; a whole-volume
        # float64 copy here would add 8 bytes per voxel and change no value.
        values = linear_zoom(np.asanyarray(image.dataobj), factors, truncate=True)
    affine = np.array(image.affine, copy=True)
    affine[:3, :3] /= factors
    return nib.Nifti1Image(values, affine)


def split_ct(
    image: nib.Nifti1Image, *, force_split: bool, multimodel: bool
) -> tuple[nib.Nifti1Image, ...]:
    """Use upstream's three overlapping z slabs for large multi-model volumes or on request.

    Splitting happens for multi-model runs whose grid exceeds 512*512*900 voxels with more
    than 200 slices, or when ``force_split``. The slabs cover the thirds of the z axis, each
    extended by a margin of about 20 slices into its neighbors. Slabs are views of the
    existing model-grid values, retaining their dtype;
    ``join_slabs`` drops the margins again. Raises ``InvalidInputError`` if a split is
    requested for fewer than 60 slices.
    """
    depth = image.shape[2]
    split = force_split or (multimodel and np.prod(image.shape) > 512 * 512 * 900 and depth > 200)
    if not split:
        return (image,)
    if depth < 60:
        raise InvalidInputError("Splitting requires at least 60 slices on the model grid")
    third, margin = depth // 3, 20
    # resample_ct already staged int32 values; get_fdata would cache a full FP64 copy.
    values = np.asanyarray(image.dataobj)
    # Each slab retains the upstream staging affine; merge uses voxel indices.
    slices = (
        slice(None, third + margin),
        slice(third + 1 - margin, 2 * third + margin),
        slice(2 * third + 1 - margin, None),
    )
    return tuple(nib.Nifti1Image(values[:, :, item], image.affine) for item in slices)


def join_slabs(slabs: Sequence[Labels], shape: tuple[int, ...]) -> Labels:
    """Join one volume, or three ``split_ct`` slab predictions, into labels of ``shape``.

    Each adjacent pair overlaps by 39 slices. The merge discards 20 slices from
    the end of the earlier slab and 19 from the start of the later slab, so each
    z slice comes from exactly one prediction.
    """
    if len(slabs) == 1:
        return slabs[0]
    joined = np.empty(shape, dtype=np.uint8)
    ownership = slab_ownership(shape[2], len(slabs))
    for slab, (source, destination) in zip(slabs, ownership, strict=True):
        joined[:, :, destination] = slab[:, :, source]
    return joined


def slab_ownership(depth: int, count: int) -> tuple[tuple[slice, slice], ...]:
    """Map the interior of each prediction slab to the global z slices it owns."""
    if count == 1:
        return ((slice(None), slice(None)),)
    if count != 3:
        raise ModelExecutionError("Expected one volume or three prediction slabs")
    third = depth // 3
    return (
        (slice(None, -20), slice(None, third)),
        (slice(19, -20), slice(third, 2 * third)),
        (slice(19, None), slice(2 * third, None)),
    )


def restore_labels(
    labels: Labels,
    canonical: nib.Nifti1Image,
    source: nib.Nifti1Image,
) -> nib.Nifti1Image:
    """Restore nearest-neighbor labels to the exact source shape, affine and orientation.

    ``labels`` is on the resampled grid of ``canonical`` (the ``canonical_ct`` image of
    ``source``). One nearest-neighbor gather scales labels to the canonical shape
    and reorients them in NIfTI storage order on the source grid. Raises
    ``ModelExecutionError`` if the restored shape or affine differs from the source.
    """
    return RestorationGrid.from_images(canonical, source).restore(labels)


@dataclass(frozen=True)
class RestorationGrid:
    """Original NIfTI geometry needed to restore labels after releasing the source CT."""

    canonical_shape: tuple[int, ...]
    canonical_affine: NDArray[np.float64]
    source_shape: tuple[int, ...]
    source_affine: NDArray[np.float64]
    header: nib.Nifti1Header

    @classmethod
    def from_images(cls, canonical: nib.Nifti1Image, source: nib.Nifti1Image) -> RestorationGrid:
        """Retain the affine, dimensions and header independently of voxel storage."""
        return cls(
            canonical.shape, spatial_affine(canonical), source.shape,
            spatial_affine(source), source.header.copy(),
        )

    def restore(self, labels: Labels) -> nib.Nifti1Image:
        """Scale model-grid labels and reverse the canonical orientation."""
        factors = np.asarray(self.canonical_shape) / np.asarray(labels.shape)
        transform = _ORIENTATIONS.ornt_transform(
            _ORIENTATIONS.axcodes2ornt("RAS"),
            _ORIENTATIONS.io_orientation(self.source_affine),
        )
        restored = nearest_labels(labels, factors, transform)
        affine = self.canonical_affine @ _ORIENTATIONS.inv_ornt_aff(
            transform, self.canonical_shape
        )
        if restored.shape != self.source_shape or not np.allclose(
            affine, self.source_affine, rtol=0, atol=1e-5
        ):
            raise ModelExecutionError("Restored segmentation geometry differs from its CT input")
        return _label_image(restored, self.source_affine, self.header)


def published_labels(image: nib.Nifti1Image) -> nib.Nifti1Image:
    """Share the label array on the exact grid a reader gets from the output.

    A NIfTI-2 scan or conversion to millimeters can give the image a more
    precise in-memory affine than its NIfTI-1 sform. Use the written header's
    transform for both the grid check and the derived physical measurements.
    """
    affine = cast(NiftiHeader, image.header).get_best_affine()
    return nib.Nifti1Image(np.asanyarray(image.dataobj), affine, image.header)


def source_labels(labels: Labels, source: nib.Nifti1Image) -> nib.Nifti1Image:
    """Wrap uint8 labels with the source affine and a copy of its header."""
    return _label_image(labels, spatial_affine(source), source.header)


def _label_image(
    labels: Labels, affine: NDArray[np.float64], source_header: nib.Nifti1Header,
) -> nib.Nifti1Image:
    header = source_header.copy()
    cast(DtypeSetter, header).set_data_dtype(np.uint8)
    return nib.Nifti1Image(labels, affine, header)


def crop_ct(
    source: nib.Nifti1Image, mask: NDArray[np.bool_], margin_mm: float, *,
    preserve_float: bool = False,
) -> tuple[nib.Nifti1Image, tuple[slice, slice, slice]]:
    """Crop CT to a nonempty source-grid mask's bounding box plus a margin, staged as int32.

    The margin converts to whole voxels per source axis by truncation, using
    affine column norms as upstream's header-free copy does. Cropped values
    truncate to int32 before reorientation and resampling unless low-range MRI
    needs float32. The affine translation moves to the first retained voxel.
    """
    affine = spatial_affine(source)
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    margin = (np.full(3, margin_mm) / zooms).astype(int)
    bounds = binary_mask_slices(mask)
    if bounds is None:
        raise IndexError("Cannot crop CT to an empty mask")
    lower = [max(0, s.start - pad) for s, pad in zip(bounds, margin, strict=True)]
    upper = [
        min(size, s.stop + pad) for s, pad, size in zip(bounds, margin, mask.shape, strict=True)
    ]
    box = (slice(lower[0], upper[0]), slice(lower[1], upper[1]), slice(lower[2], upper[2]))
    values = np.asanyarray(source.dataobj)[box].astype(np.float32 if preserve_float else np.int32)
    shifted = np.array(affine, dtype=np.float64, copy=True)
    shifted[:3, 3] = (shifted @ np.array([*lower, 1], dtype=np.float64))[:3]
    return nib.Nifti1Image(values, shifted), box
