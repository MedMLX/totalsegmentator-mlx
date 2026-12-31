"""Subtask argument validation, two-part MRI merge, crop remap, and declaration contracts."""

from __future__ import annotations

import importlib
import json
import tomllib
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import NoReturn, cast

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
from totalsegmentator_mlx.engine import Networks, runtime_lock
from totalsegmentator_mlx.models import SOURCE_PROFILE, Mode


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
    profiles: list[object] | None = None,
    *,
    references: list[weakref.ReferenceType[object]] | None = None,
) -> None:
    """Stub the external nnunet_mlx boundary without touching subtask internals."""

    def stub_load_bundle(folder: Path, **kwargs: object) -> _StubBundle:
        if profiles is not None:
            profiles.append(kwargs["source_profile"])
        return _StubBundle(task_id=int(Path(folder).name))

    class StubPredictor:
        def __init__(self, bundle: _StubBundle, **_kwargs: object) -> None:
            self._task_id = bundle.task_id
            if references is not None:
                references.extend((weakref.ref(self), weakref.ref(bundle)))

        def predict_nifti(self, image: nib.Nifti1Image) -> nib.Nifti1Image:
            return nib.Nifti1Image(predict_fn(self._task_id, image), image.affine)

    monkeypatch.setattr(nnunet_runtime, "runtime_info", _StubRuntimeInfo)
    monkeypatch.setattr(nnunet_mlx, "load_model_bundle", stub_load_bundle)
    monkeypatch.setattr(nnunet_mlx, "ModelFolderPredictor", StubPredictor)


def _write_subtask_folder(
    root: Path,
    task_id: int,
    *,
    channel_name: subtasks.ChannelName,
    labels: dict[str, int],
) -> None:
    folder = root / str(task_id)
    checkpoint = folder / "fold_0" / "checkpoint_final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.safetensors").write_bytes(b"weights")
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
    """Reject bad totalsegmentator-mr arguments before reading the scan, MLX or weights."""

    def fail_download(model_id: str, **_options: object) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before validating arguments")

    def fail_weights(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("resolved weights before validating MR arguments")

    def fail_mlx() -> NoReturn:
        raise AssertionError("imported MLX before validating MR arguments")

    def fail_read(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("read scan before validating MR arguments")

    monkeypatch.setattr("medmlx_core.weights.weights_dir", fail_download)
    monkeypatch.setattr(subtasks, "cached_model_folder", fail_weights)
    monkeypatch.setattr(subtasks, "import_mlx", fail_mlx)
    monkeypatch.setattr(subtasks, "read_volume", fail_read)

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

    with pytest.raises(InvalidInputError):
        subtasks.run_mr(
            image_path=tmp_path / "missing.nii.gz",
            output_dir=tmp_path / "out",
            weights_path=None,
            mode=mode,
            classes=classes,
            roi_subset=roi_subset,
        )


def test_mr_model_rejects_invalid_classes_before_reading_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loaded TotalSegmentatorMRModel rejects invalid classes before reading the scan."""
    root = tmp_path / "weights"
    root.mkdir()

    def fail_read(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("read scan before validating MR classes")

    with subtasks.load_mr(weights_path=root) as model:
        monkeypatch.setattr(subtasks, "read_volume", fail_read)
        with pytest.raises(InvalidInputError, match="canonical"):
            model.run(
                image_path=tmp_path / "missing.nii.gz",
                output_dir=tmp_path / "out",
                classes=["not_an_organ"],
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
    assert len(subtask_entries) == 26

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


def test_headneck_muscles_merges_two_parts_and_teeth_runs_two_stage_crop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """headneck_muscles merges 778/779 to 1..23; teeth chains 298 -> 115 -> 113."""
    root = tmp_path / "weights"
    _write_subtask_folder(root, 298, channel_name="CT", labels={"background": 0, "skull": 91})
    _write_subtask_folder(
        root, 778, channel_name="CT",
        labels=dict(subtasks.HEADNECK_MUSCLES_SPEC.dataset_labels[778]),
    )
    _write_subtask_folder(
        root, 779, channel_name="CT",
        labels=dict(subtasks.HEADNECK_MUSCLES_SPEC.dataset_labels[779]),
    )
    _write_subtask_folder(
        root, 115, channel_name="CT",
        labels=dict(subtasks.CRANIOFACIAL_STRUCTURES_SPEC.dataset_labels[115]),
    )
    _write_subtask_folder(
        root, 113, channel_name="CBCT",
        labels=dict(subtasks.TEETH_SPEC.dataset_labels[113]),
    )

    ct = tmp_path / "head.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.diag([6.0, 6.0, 6.0, 1.0])),
        ct,
    )
    called: list[int] = []

    skull_found = True

    def predict(task_id: int, image: nib.Nifti1Image) -> NDArray[np.uint8]:
        called.append(task_id)
        out = np.zeros(image.shape, dtype=np.uint8)
        if task_id == 298 and skull_found:
            out[2:6, 2:6, 2:6] = 91  # skull
            out[1:3, 1:3, 1:3] = 50  # vertebrae_C1
        elif task_id == 778:
            out[:16, :16, :16] = 1
        elif task_id == 779:
            out[-16:, -16:, -16:] = 12  # remaps to 23
        elif task_id == 115:
            out[16:48, 16:48, 16:48] = 2  # teeth_lower
        elif task_id == 113:
            out[:16, :16, :16] = 11  # upper_right_central_incisor_fdi11
        return out

    references: list[weakref.ReferenceType[object]] = []

    def check_released() -> None:
        assert all(ref() is None for ref in references)
        references.clear()

    _patch_nnunet(monkeypatch, predict, references=references)
    monkeypatch.setattr("mlx.core.clear_cache", check_released)
    hn = subtasks.run_headneck_muscles(
        image_path=ct, output_dir=tmp_path / "hn_out", weights_path=root
    )
    hn_mask = np.asanyarray(load_nifti(hn["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert called == [298, 778, 779]
    assert not references
    assert {1, 23}.issubset(set(np.unique(hn_mask).tolist()))

    called.clear()
    teeth = subtasks.run_teeth(image_path=ct, output_dir=tmp_path / "teeth_out", weights_path=root)
    teeth_mask = np.asanyarray(load_nifti(teeth["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert called == [298, 115, 113]
    assert 11 in set(np.unique(teeth_mask).tolist())

    skull_found = False
    called.clear()
    fallback = subtasks.run_teeth(
        image_path=ct, output_dir=tmp_path / "no_skull", weights_path=root
    )
    assert called == [298, 115, 113]
    assert 11 in np.asanyarray(load_nifti(fallback["outputs"]["mask"]).dataobj)

    called.clear()
    final = subtasks.run_craniofacial_structures(
        image_path=ct, output_dir=tmp_path / "direct", weights_path=root
    )
    assert called == [298]
    assert not np.any(np.asanyarray(load_nifti(final["outputs"]["mask"]).dataobj))


def test_subtask_prediction_waits_for_the_total_networks_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subtask on another thread cannot predict while ``total`` holds the Metal lock."""
    root = tmp_path / "weights"
    labels = {"background": 0, "body_trunc": 1, "body_extremities": 2}
    _write_subtask_folder(root, 299, channel_name="CT", labels=labels)
    scan = tmp_path / "scan.nii.gz"
    save_nifti(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4)), scan)
    reached, predicted = Event(), Event()

    def ready() -> _StubRuntimeInfo:
        reached.set()
        return _StubRuntimeInfo()

    def predict(_task_id: int, image: nib.Nifti1Image) -> NDArray[np.uint8]:
        predicted.set()
        return np.ones(image.shape, dtype=np.uint8)

    _patch_nnunet(monkeypatch, predict)
    monkeypatch.setattr(nnunet_runtime, "runtime_info", ready)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with runtime_lock:
            Networks(retain=False).close()
            pending = worker.submit(
                subtasks.run_body, image_path=scan, output_dir=tmp_path / "out", weights_path=root,
            )
            assert reached.wait(20)
            assert not predicted.wait(0.2)
        pending.result(timeout=20)
    assert predicted.is_set()


def test_body_and_body_mr_select_standard_and_fast_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Body subtasks dispatch 299/300 (CT) and 597/598 (MRI) by mode and reject unknown modes."""
    root = tmp_path / "weights"
    lbl = {"background": 0, "body_trunc": 1, "body_extremities": 2}
    for tid, ch in ((299, "CT"), (300, "CT"), (597, "MR"), (598, "MR")):
        _write_subtask_folder(root, tid, channel_name=cast(subtasks.ChannelName, ch), labels=lbl)
    scan = tmp_path / "scan.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.diag([6.0, 6.0, 6.0, 1.0])),
        scan,
    )
    called: list[int] = []
    profiles: list[object] = []
    _patch_nnunet(
        monkeypatch,
        lambda tid, img: (called.append(tid), np.ones(img.shape, dtype=np.uint8))[1],
        profiles,
    )
    results = [
        subtasks.run_body(image_path=scan, output_dir=tmp_path / "b1", weights_path=root),
        subtasks.run_body(
            image_path=scan, output_dir=tmp_path / "b2", weights_path=root, mode="fast"
        ),
        subtasks.run_body_mr(image_path=scan, output_dir=tmp_path / "bm1", weights_path=root),
        subtasks.run_body_mr(
            image_path=scan, output_dir=tmp_path / "bm2", weights_path=root, mode="fast"
        ),
    ]
    assert called == [299, 300, 597, 598]
    default = subtasks.SUBTASK_SOURCE_PROFILE
    assert profiles == [default, SOURCE_PROFILE, default, default]
    assert [result["details"]["source_profile"] for result in results] == profiles
    with pytest.raises(InvalidInputError):
        subtasks.run_body(
            image_path=scan,
            output_dir=tmp_path / "bad",
            weights_path=root,
            mode=cast(subtasks.BodyMode, "coarse"),
        )
