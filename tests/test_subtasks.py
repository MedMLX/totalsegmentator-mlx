"""Subtask argument validation, two-part MRI merge, crop remap, and declaration contracts."""

from __future__ import annotations

import importlib
import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, cast

import nibabel as nib
import nnunet_mlx
import nnunet_mlx.runtime as nnunet_runtime
import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import save_nifti
from nifti_io import load_nifti
from numpy.typing import NDArray

from totalsegmentator_mlx import subtasks
from totalsegmentator_mlx.models import Mode


@dataclass(frozen=True)
class _StubRuntimeInfo:
    backend: str = "metal"


@dataclass(frozen=True)
class _StubBundle:
    task_id: int
    mirroring_axes: tuple[int, ...] = ()


def _patch_nnunet(
    monkeypatch: pytest.MonkeyPatch,
    predict_fn: Callable[[int, nib.Nifti1Image], NDArray[np.uint8]],
) -> None:
    """Stub the external nnunet_mlx boundary without touching subtask internals."""

    def stub_load_bundle(folder: Path, **_kwargs: object) -> _StubBundle:
        return _StubBundle(task_id=int(Path(folder).name))

    class StubPredictor:
        def __init__(self, bundle: _StubBundle, **_kwargs: object) -> None:
            self._task_id = bundle.task_id

        def predict_nifti(self, image: nib.Nifti1Image) -> nib.Nifti1Image:
            return nib.Nifti1Image(predict_fn(self._task_id, image), image.affine)

    monkeypatch.setattr(nnunet_runtime, "runtime_info", _StubRuntimeInfo)
    monkeypatch.setattr(nnunet_mlx, "load_model_bundle", stub_load_bundle)
    monkeypatch.setattr(nnunet_mlx, "ModelFolderPredictor", StubPredictor)


def _write_subtask_folder(
    root: Path,
    task_id: int,
    *,
    channel_name: Literal["CT", "MR"],
    labels: dict[str, int],
) -> None:
    folder = root / str(task_id)
    checkpoint = folder / "fold_0" / "checkpoint_final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.safetensors").touch()
    (checkpoint / "state.json").write_text("{}")
    (folder / "plans.json").write_text(json.dumps({"dataset_name": f"Dataset{task_id}_Test"}))
    (folder / "dataset.json").write_text(
        json.dumps({"channel_names": {"0": channel_name}, "labels": labels})
    )


@pytest.mark.parametrize(
    "problem",
    ["unknown_mode", "unknown_class", "classes_and_roi", "string_classes"],
)
def test_mr_rejects_invalid_arguments_before_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    """Reject bad totalsegmentator-mr arguments before touching weights or MLX."""

    def fail_download(model_id: str, **options: object) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before validating arguments")

    monkeypatch.setattr("medmlx_core.weights.weights_dir", fail_download)
    mri = tmp_path / "mri.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.diag([1.5, 1.5, 1.5, 1.0])),
        mri,
    )
    mode: Mode = "standard"
    classes: list[str] | str | None = None
    roi_subset: list[str] | None = None
    if problem == "unknown_mode":
        mode = cast(Mode, "fastest")
    elif problem == "unknown_class":
        classes = ["not_an_organ"]
    elif problem == "classes_and_roi":
        classes = ["liver"]
        roi_subset = ["spleen"]
    else:
        classes = "liver"

    root = tmp_path / "weights"
    for tid in (850, 851, 852):
        _write_subtask_folder(
            root,
            tid,
            channel_name="MR",
            labels={"background": 0, **{v: k for k, v in subtasks.MR_LABELS.items()}},
        )

    with pytest.raises(InvalidInputError):
        subtasks.run_mr(
            image_path=mri,
            output_dir=tmp_path / "out",
            weights_path=root,
            mode=mode,
            classes=classes,
            roi_subset=roi_subset,
        )


def test_mr_standard_merges_two_parts_and_filters_classes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standard MRI merges Dataset850 (1..29) and Dataset851 (30..50) and keeps global IDs."""
    root = tmp_path / "weights"
    part_850 = {"background": 0, **{subtasks.MR_LABELS[i]: i for i in range(1, 30)}}
    part_851 = {"background": 0, **{subtasks.MR_LABELS[i]: i - 29 for i in range(30, 51)}}
    _write_subtask_folder(root, 850, channel_name="MR", labels=part_850)
    _write_subtask_folder(root, 851, channel_name="MR", labels=part_851)

    mri = tmp_path / "mri.nii.gz"
    save_nifti(
        nib.Nifti1Image(
            np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(4, 4, 4),
            np.diag([1.5, 1.5, 1.5, 1.0]),
        ),
        mri,
    )

    def predict(task_id: int, image: nib.Nifti1Image) -> NDArray[np.uint8]:
        out = np.zeros(image.shape, dtype=np.uint8)
        if task_id == 850:
            out[0, 0, 0] = 5  # liver -> global 5
            out[0, 0, 1] = 1  # spleen -> global 1 (filtered out)
        elif task_id == 851:
            out[1, 1, 1] = 21  # brain -> local 21 remaps to global 50
            out[1, 1, 2] = 1  # humerus_left -> global 30 (filtered out)
        return out

    _patch_nnunet(monkeypatch, predict)

    result = subtasks.run_mr(
        image_path=mri,
        output_dir=tmp_path / "out",
        weights_path=root,
        classes=["liver", "brain"],
    )
    mask = np.asanyarray(load_nifti(result["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert mask.shape == (4, 4, 4)
    assert int(mask[0, 0, 0]) == 5
    assert int(mask[1, 1, 1]) == 50
    assert int(mask[0, 0, 1]) == 0
    assert int(mask[1, 1, 2]) == 0
    mask_labels = result["artifacts"]["mask"].get("labels")
    assert mask_labels is not None
    assert {entry["value"]: entry["name"] for entry in mask_labels} == {
        5: "liver",
        50: "brain",
    }


def test_kidney_cysts_crop_remap_drops_parenchyma_and_handles_empty_roi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset789 keeps only cyst labels (1, 2), restores crop boxes, and skips on empty ROI."""
    root = tmp_path / "weights"
    _write_subtask_folder(root, 298, channel_name="CT", labels={"background": 0, "kidney_right": 2})
    _write_subtask_folder(
        root,
        789,
        channel_name="CT",
        labels=dict(subtasks.KIDNEY_CYSTS_SPEC.dataset_labels[789]),
    )
    ct = tmp_path / "ct.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.diag([6.0, 6.0, 6.0, 1.0])),
        ct,
    )

    called_tasks: list[int] = []
    empty_crop = False

    def predict(task_id: int, image: nib.Nifti1Image) -> NDArray[np.uint8]:
        called_tasks.append(task_id)
        out = np.zeros(image.shape, dtype=np.uint8)
        if task_id == 298:
            if not empty_crop:
                out[3:5, 3:5, 3:5] = 2  # kidney_right ROI
            return out
        # Dataset789 outputs cyst labels (1, 2) and kidney parenchyma labels (3, 4).
        out[0, 0, 0] = 1
        out[-1, -1, -1] = 2
        out[1, 1, 1] = 3
        out[2, 2, 2] = 4
        return out

    _patch_nnunet(monkeypatch, predict)

    result = subtasks.run_kidney_cysts(
        image_path=ct, output_dir=tmp_path / "out_nonempty", weights_path=root
    )
    mask = np.asanyarray(load_nifti(result["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert called_tasks == [298, 789]
    assert set(np.unique(mask).tolist()) == {0, 1, 2}

    called_tasks.clear()
    empty_crop = True
    empty_result = subtasks.run_kidney_cysts(
        image_path=ct, output_dir=tmp_path / "out_empty", weights_path=root
    )
    empty_mask = np.asanyarray(load_nifti(empty_result["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert called_tasks == [298]
    assert np.count_nonzero(empty_mask) == 0


def test_small_range_float_mri_preserves_fractional_intensities_unlike_ct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resampling preserves float32 for [0, 1] MRI while truncating CT to int32."""
    root = tmp_path / "weights"
    _write_subtask_folder(
        root,
        756,
        channel_name="MR",
        labels={"background": 0, **{v: k for k, v in subtasks.VERTEBRAE_MR_LABELS.items()}},
    )
    _write_subtask_folder(
        root,
        343,
        channel_name="CT",
        labels={"background": 0, **{v: k for k, v in subtasks.TRUNK_CAVITY_LABELS.items()}},
    )
    scan = tmp_path / "unit_float.nii.gz"
    save_nifti(
        nib.Nifti1Image(
            np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(4, 4, 4),
            np.diag([3.0, 3.0, 3.0, 1.0]),
        ),
        scan,
    )

    seen_dtypes: dict[int, np.dtype[np.generic]] = {}
    seen_values: dict[int, NDArray[np.float64]] = {}

    def predict(task_id: int, image: nib.Nifti1Image) -> NDArray[np.uint8]:
        raw = np.asanyarray(image.dataobj)
        seen_dtypes[task_id] = raw.dtype
        seen_values[task_id] = raw.astype(np.float64)
        return np.zeros(image.shape, dtype=np.uint8)

    _patch_nnunet(monkeypatch, predict)

    subtasks.run_vertebrae_mr(image_path=scan, output_dir=tmp_path / "mr_out", weights_path=root)
    subtasks.run_trunk_cavities(image_path=scan, output_dir=tmp_path / "ct_out", weights_path=root)

    assert seen_dtypes[756] == np.float32
    assert bool(np.any((seen_values[756] > 0.1) & (seen_values[756] < 0.9)))
    assert seen_dtypes[343] == np.int32


def test_task_entry_points_expose_valid_medmlx_declarations() -> None:
    """Every pyproject subtask entry point exposes a self-consistent ModelDeclaration."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    entry_points = tomllib.loads(pyproject.read_text())["project"]["entry-points"]["medmlx.models"]
    subtask_entries = {
        model_id: target
        for model_id, target in entry_points.items()
        if model_id != "totalsegmentator"
    }
    assert len(subtask_entries) == 10

    for model_id, target in subtask_entries.items():
        mod_name, attr = target.split(":")
        module = importlib.import_module(mod_name)
        decl = getattr(module, attr)
        assert decl["id"] == model_id
        assert decl["run"] == f"{mod_name}:run"
        assert decl["cohort"] == f"{mod_name}:load_model"
        assert callable(module.run)
        assert callable(module.load_model)
        assert decl["peak_memory_gb"] > 0
        assert decl["labels"]
