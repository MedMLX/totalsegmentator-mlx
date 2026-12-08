"""Check slab ownership, source-grid export and parity with upstream SciPy zoom."""

from collections.abc import Sequence
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from typing import Literal, Protocol, cast

import nibabel as nib
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from medmlx_core.volumes import NiftiHeader
from nifti_io import load_nifti
from numpy.typing import NDArray

from totalsegmentator_mlx import run
from totalsegmentator_mlx.geometry import join_slabs, resample_ct, split_ct
from totalsegmentator_mlx.imageio import ImageWriter
from totalsegmentator_mlx.resampling import cubic_zoom, nearest_labels


class ScipyZoom(Protocol):
    """The float64 SciPy zoom calls used as independent resampling references."""

    def __call__(
        self,
        input: NDArray[np.float64],
        zoom: NDArray[np.float64],
        *,
        order: Literal[0, 3],
        mode: Literal["nearest"],
    ) -> NDArray[np.float64]:
        """Run SciPy zoom as the independent resampling reference."""
        ...


class SerializedImage(Protocol):
    """NIfTI serialization without optional writer keyword arguments."""

    def to_bytes(self) -> bytes:
        """Serialize a NIfTI image to bytes."""
        ...


scipy_zoom = cast(ScipyZoom, import_module("scipy.ndimage").zoom)


@pytest.mark.parametrize("order", [0, 3])
@pytest.mark.parametrize("factor", [None, 1.0, 0.99])
@pytest.mark.parametrize(
    "shape,target",
    [((1, 3, 7), (5, 1, 9)), ((17, 21, 6), (27, 18, 17)), ((16, 15, 14), (7, 11, 3))],
)
def test_resampling_matches_scipy_coordinates_and_cubic_coefficients(
    order: Literal[0, 3],
    factor: float | None,
    shape: tuple[int, int, int],
    target: tuple[int, int, int],
    ct_data: NDArray[np.float32],
) -> None:
    """Compare nearest and cubic resampling exactly with SciPy across shapes."""
    image = ct_data[200:200 + shape[0], 200:200 + shape[1], 40:40 + shape[2]]
    source = np.asarray(image > 50, dtype=np.uint8) if order == 0 else image.astype(">f8")
    source = source.transpose(2, 1, 0)[::-1]
    factors = np.asarray(target) / source.shape if factor is None else np.full(3, factor)
    if order == 0:
        # The original outer workflow sampled a float64 copy of the uint8 labels.
        expected = scipy_zoom(source.astype(np.float64), factors, order=0, mode="nearest")
        expected = expected.astype(np.uint8)
        actual = nearest_labels(source, factors)
    else:
        float_source = cast(NDArray[np.float64], source)
        expected = scipy_zoom(float_source, factors, order=3, mode="nearest")
        actual = cubic_zoom(float_source, factors)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


def test_ct_resampling_preserves_scaled_int32_values_and_affine(
    ct_data: NDArray[np.float32],
) -> None:
    """Compare scaled CT resampling and output affine with SciPy."""
    values = ct_data[200:207, 200:209, 40:50].astype(np.int16)
    affine = np.array([[0, -2.3, 0, 11], [1.7, 0, 0, -8], [0, 0, 3.1, 4], [0, 0, 0, 1]])
    source = nib.Nifti1Image(values, affine)
    source.header["scl_slope"], source.header["scl_inter"] = 1.5, -1024
    source = nib.Nifti1Image.from_bytes(cast(SerializedImage, source).to_bytes())
    factors = np.asarray(source.header.get_zooms(), dtype=np.float64) / 1.5
    decoded = cast(NDArray[np.float64], source.get_fdata())
    expected = scipy_zoom(decoded, factors, order=3, mode="nearest").astype(np.int32)
    expected_affine = np.array(source.affine, copy=True)
    expected_affine[:3, :3] /= factors

    actual = resample_ct(source, 1.5)

    assert actual.get_data_dtype() == np.dtype(np.int32)
    np.testing.assert_array_equal(actual.dataobj, expected)
    np.testing.assert_array_equal(actual.affine, expected_affine)


@pytest.mark.parametrize("order", ["C", "F"])
def test_split_ct_keeps_native_integer_slab_views(
    order: Literal["C", "F"], ct_data: NDArray[np.float32],
) -> None:
    """Split an already resampled CT without allocating another full-volume dtype."""
    values = np.array(ct_data[200:203, 200:205, :90], dtype=np.int32, order=order)
    image = nib.Nifti1Image(values, np.diag([1.5, 1.5, 1.5, 1.0]))
    slabs = split_ct(image, force_split=True, multimodel=True)
    for slab, interval in zip(slabs, (slice(0, 50), slice(11, 80), slice(41, 90)), strict=True):
        actual = np.asanyarray(slab.dataobj)
        assert actual.dtype == np.int32
        assert np.shares_memory(actual, values)
        np.testing.assert_array_equal(actual, values[:, :, interval])
        np.testing.assert_array_equal(slab.affine, image.affine)


@settings(derandomize=True)
@given(depth=st.integers(60, 291), width=st.integers(1, 5), height=st.integers(1, 7))
@example(depth=60, width=1, height=3)
@example(depth=61, width=2, height=1)
@example(depth=62, width=2, height=5)
def test_split_and_join_preserve_global_voxels_and_seam_ownership(
    depth: int, width: int, height: int
) -> None:
    """Each output voxel comes from its original position in the owning third."""
    shape = (width, height, depth)
    values = np.arange(width * height * depth, dtype=np.int32).reshape(shape)
    source = nib.Nifti1Image(values, np.diag([1.5, 1.5, 1.5, 1.0]))
    slabs = [
        np.asarray(slab.dataobj, dtype=np.int32)
        for slab in split_ct(source, force_split=True, multimodel=True)
    ]
    assert len(slabs) == 3
    for left, right in pairwise(slabs):
        assert int(left[0, 0, -1] - right[0, 0, 0]) + 1 == 39
    # Encode the input voxel and predictor identity, so predictions disagree
    # for the same voxel in an overlap.
    predictions = [
        (3 * (slab % 83) + owner).astype(np.uint8)
        for owner, slab in enumerate(slabs)
    ]

    first_seam = depth // 3
    depth_indices = np.arange(depth)
    owners = np.searchsorted([first_seam, 2 * first_seam], depth_indices, side="right")
    expected = (3 * (values % 83) + owners).astype(np.uint8)
    np.testing.assert_array_equal(join_slabs(predictions, shape), expected, strict=True)


type SpatialUnit = Literal["mm", "meter", "micron"]
type Forms = Literal["sform", "qform", "both"]
_TO_MM: dict[SpatialUnit, float] = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
_IN_PLANE_SPACING = st.sampled_from((1.5, 3.0, 4.5, 6.0))
_DIRECTION = st.sampled_from((-1, 1))


def _storage_order[T: np.generic](
    values: NDArray[T], permutation: Sequence[int], signs: tuple[int, int, int]
) -> NDArray[T]:
    """Apply the chosen source-axis order and directions to canonical voxel values."""
    return values.transpose(permutation)[tuple(slice(None, None, sign) for sign in signs)]


def _controlled_labels(values: NDArray[np.int32]) -> NDArray[np.uint8]:
    """Return spatially varying valid labels for the 3 mm model."""
    return ((values // 11) % 117 + 1).astype(np.uint8)


class _ControlledFastPredictor:
    """Replace only learned inference so the geometry has an independent oracle."""

    def predict_nifti(self, source: nib.Nifti1Image) -> nib.Nifti1Image:
        labels = _controlled_labels(np.asarray(source.dataobj, dtype=np.int32))
        return nib.Nifti1Image(labels, source.affine)


@settings(max_examples=48, derandomize=True, deadline=None)
@given(
    shape=st.tuples(st.integers(2, 7), st.integers(2, 8), st.integers(60, 95)),
    spacing=st.tuples(_IN_PLANE_SPACING, _IN_PLANE_SPACING, st.sampled_from((3.0, 4.5, 6.0))),
    permutation=st.permutations((0, 1, 2)),
    signs=st.tuples(_DIRECTION, _DIRECTION, _DIRECTION),
    angle=st.integers(3, 29),
    unit=st.sampled_from(("mm", "meter", "micron")),
    forms=st.sampled_from(("sform", "qform", "both")),
)
@example(
    shape=(2, 5, 61), spacing=(1.5, 6.0, 3.0), permutation=[2, 0, 1],
    signs=(-1, 1, -1), angle=17, unit="mm", forms="qform",
)
@example(
    shape=(1, 4, 62), spacing=(6.0, 4.5, 3.0), permutation=[1, 2, 0],
    signs=(1, -1, 1), angle=23, unit="meter", forms="both",
)
def test_forced_split_export_preserves_source_geometry(
    tmp_path_factory: pytest.TempPathFactory,
    geometry_model_root: Path,
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    permutation: Sequence[int],
    signs: tuple[int, int, int],
    angle: int,
    unit: SpatialUnit,
    forms: Forms,
) -> None:
    """Compare the published mask with independent SciPy restoration and the source header."""
    radians = np.deg2rad(float(angle))
    c, s = np.cos(radians), np.sin(radians)
    canonical = np.eye(4)
    canonical[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag(spacing)
    canonical[:3, 3] = (11.25, -27.5, 8.125)
    to_canonical = np.zeros((4, 4))
    to_canonical[3, 3] = 1
    for source_axis, ras_axis in enumerate(permutation):
        to_canonical[ras_axis, source_axis] = signs[source_axis]
        if signs[source_axis] < 0:
            to_canonical[ras_axis, 3] = shape[ras_axis] - 1
    affine = canonical @ to_canonical
    affine[:3] /= _TO_MM[unit]

    x, y, z = np.indices(shape, dtype=np.int32)
    ct = (17 * x + 11 * y + 23 * z + 5 * (z % 7) ** 2 - 500).astype(np.int16)
    folder = tmp_path_factory.mktemp("source-grid")
    path = folder / "source.nii.gz"
    image = nib.Nifti1Image(_storage_order(ct, permutation, signs), affine)
    header = cast(NiftiHeader, image.header)
    header.set_xyzt_units(unit)
    header.set_sform(affine, code=0 if forms == "qform" else 1)
    header.set_qform(affine, code=0 if forms == "sform" else 1)
    cast(ImageWriter, image).to_filename(path)
    source = load_nifti(path)

    assert source.affine is not None
    physical = np.array(source.affine, dtype=np.float64, copy=True)
    physical[:3] *= _TO_MM[unit]
    # Reorder the measured column norms into RAS order. NIfTI-1 records zooms
    # as float32 when the canonical staging header is created.
    zooms = np.linalg.norm(physical[:3, :3], axis=0)[np.argsort(permutation)]
    factors = zooms.astype(np.float32).astype(np.float64) / 3.0
    prepared = (
        ct.astype(np.int32)
        if np.all(factors == 1)
        else scipy_zoom(ct.astype(np.float64), factors, order=3, mode="nearest").astype(np.int32)
    )
    reference = _controlled_labels(prepared).astype(np.float64)
    restored = scipy_zoom(
        reference, np.asarray(shape) / reference.shape, order=0, mode="nearest"
    ).astype(np.uint8)

    def load_predictor(_folder: Path, _task_id: int) -> _ControlledFastPredictor:
        return _ControlledFastPredictor()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("totalsegmentator_mlx.engine._load_predictor", load_predictor)
        result = run(
            image_path=path, output_dir=folder / "out", weights_path=geometry_model_root,
            mode="fast", force_split=True,
        )

    mask = load_nifti(result["outputs"]["mask"])
    assert mask.shape == source.shape
    assert mask.header.get_xyzt_units()[0] == "mm"
    np.testing.assert_array_equal(
        np.asanyarray(mask.dataobj), _storage_order(restored, permutation, signs), strict=True
    )
    if unit == "mm":
        np.testing.assert_array_equal(mask.affine, source.affine, strict=True)
        output_header = cast(NiftiHeader, mask.header)
        source_header = cast(NiftiHeader, source.header)
        np.testing.assert_array_equal(
            output_header.get_sform(), source_header.get_sform(), strict=True
        )
        np.testing.assert_array_equal(
            output_header.get_qform(), source_header.get_qform(), strict=True
        )
        assert int(output_header["sform_code"]) == int(source_header["sform_code"])
        assert int(output_header["qform_code"]) == int(source_header["qform_code"])
    else:
        np.testing.assert_array_equal(
            mask.affine, physical.astype(np.float32).astype(np.float64), strict=True
        )
