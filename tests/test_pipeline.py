"""Runner argument rejection, publication atomicity, cleanup, and label-merge invariants."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, NoReturn, cast

import nibabel as nib
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.volumes import save_nifti
from medmlx_core.weights import pinned_revision
from nifti_io import load_nifti
from numpy.typing import NDArray

from totalsegmentator_mlx import engine, medmlx, run, run_batch
from totalsegmentator_mlx.labels import LABELS, PART_LABELS
from totalsegmentator_mlx.localization import clean_body, localization_mask
from totalsegmentator_mlx.models import Mode, Precision, model_labels
from totalsegmentator_mlx.output import merge_part


@pytest.mark.parametrize("fault", ["identity", "labels", "weights"])
def test_model_admission_fails_before_input(
    tmp_path: Path, model_root: Path, fault: str, ct_data: NDArray[np.float32],
) -> None:
    """Reject incomplete or incompatible model assets before inference."""
    folder = model_root / "295"
    if fault == "identity":
        (folder / "plans.json").write_text('{"dataset_name": "DatasetOther"}')
    elif fault == "weights":
        (folder / "fold_0" / "checkpoint_final" / "weights.safetensors").unlink()
    else:
        (folder / "dataset.json").write_text('{"labels": {}, "channel_names": {"0": "MR"}}')
    image = tmp_path / "ct.nii.gz"
    save_nifti(nib.Nifti1Image(ct_data[200:208, 200:208, 40:48].astype(np.int16), np.eye(4)), image)
    with pytest.raises(AssetNotReadyError):
        run(image_path=image, output_dir=tmp_path / "out", weights_path=model_root)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_image",
        "text_image",
        "unknown_precision",
        "string_boolean",
        "wrong_part",
        "existing_output",
        "before_download",
    ],
)
def test_segment_rejects_bad_arguments(
    tmp_path: Path, model_root: Path, monkeypatch: pytest.MonkeyPatch, problem: str,
    ct_data: NDArray[np.float32],
) -> None:
    """Each rejection category fails before inference and before any weights download."""

    def download(model_id: str, **options: object) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr("medmlx_core.weights.weights_dir", download)
    image = tmp_path / "ct.nii.gz"
    data = ct_data[200:208, 200:208, 40:48].astype(np.int16)
    save_nifti(nib.Nifti1Image(data, np.diag([1.5] * 3 + [1])), image)
    output = tmp_path / "job"
    weights: str | None = str(model_root)
    mode = "standard"
    precision = "source-fp32"
    overwrite = False
    if problem == "missing_image":
        image = tmp_path / "absent.nii.gz"
    elif problem == "text_image":
        image = tmp_path / "ct.txt"
        image.write_text("not a CT")
    elif problem == "unknown_precision":
        precision = "fast-bf16"
    elif problem == "string_boolean":
        overwrite = cast(bool, "false")
    elif problem == "wrong_part":
        with pytest.raises(InvalidInputError, match=r"ribs.*liver"):
            run(image_path=image, output_dir=output, model_part="ribs",
                classes=["rib_left_1", "liver"])
        return
    elif problem == "existing_output":
        output.mkdir()
        (output / "mask.nii.gz").write_bytes(b"previous")
    else:
        weights, mode = None, "fastest"
    with pytest.raises(InvalidInputError):
        run(
            weights_path=weights,
            image_path=str(image),
            output_dir=str(output),
            mode=cast(Mode, mode),
            precision=cast(Precision, precision),
            overwrite=overwrite,
        )


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize(
    "outcome", ["ok", "load_fails", "prepare_fails", "both_fail", "body_fails"]
)
def test_prepare_first_cleans_up_and_joins_worker_on_failure(
    tmp_path_factory: pytest.TempPathFactory,
    retain: bool,
    outcome: Literal["ok", "load_fails", "prepare_fails", "both_fail", "body_fails"],
) -> None:
    """Release MLX cache and join the prepare worker across success and failure paths."""

    class LoadFailure(RuntimeError):
        pass

    class PrepareFailure(RuntimeError):
        pass

    class BodyFailure(RuntimeError):
        pass

    load_fails = outcome in {"load_fails", "both_fail"}
    prepare_fails = outcome in {"prepare_fails", "both_fail"}
    body_fails = outcome == "body_fails"
    worker_finished = False
    cache_clears = 0
    load_calls = 0
    fail_load = load_fails
    folder = tmp_path_factory.mktemp("prepare-first")

    def fake_load(_folder: Path, _task_id: int, *, precision: Precision = "source-fp32") -> object:
        nonlocal load_calls
        load_calls += 1
        if fail_load:
            raise LoadFailure("load failed")
        return object()

    def fake_warm_up(_predictor: object, _task_id: int) -> None:
        pass

    def fake_clear() -> None:
        nonlocal cache_clears
        cache_clears += 1

    def prepare() -> str:
        nonlocal worker_finished
        try:
            if prepare_fails:
                raise PrepareFailure("prepare failed")
            return "prepared"
        finally:
            worker_finished = True

    networks = engine.Networks(retain=retain)
    empty_warmed: set[tuple[int, Precision]] = set()
    warmup = outcome == "ok"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "load_predictor", fake_load)
        patch.setattr(engine, "_warm_up", fake_warm_up)
        patch.setattr(engine, "clear_mlx_cache", fake_clear)
        patch.setattr(engine, "_warmed", empty_warmed)
        expected_error: type[Exception] | None = (
            LoadFailure
            if load_fails
            else PrepareFailure
            if prepare_fails
            else BodyFailure
            if body_fails
            else None
        )
        if expected_error is None:
            with networks.prepare_first(folder, 298, prepare, warmup=warmup) as result:
                assert result == "prepared"
        else:
            with (
                pytest.raises(expected_error),
                networks.prepare_first(folder, 298, prepare, warmup=warmup),
            ):
                if body_fails:
                    raise BodyFailure("body failed")

        assert worker_finished
        if not retain:
            assert cache_clears >= 1
        else:
            assert cache_clears == 0

        loads_before_probe = load_calls
        fail_load = False
        networks.with_part(folder, 298, lambda _predictor: None)
        if not retain or load_fails or prepare_fails:
            assert load_calls == loads_before_probe + 1
        else:
            assert load_calls == loads_before_probe


class _StubPredictor:
    def predict_nifti(self, source: nib.Nifti1Image) -> nib.Nifti1Image:
        return nib.Nifti1Image(np.ones(source.shape, dtype=np.uint8), source.affine)


def test_label_only_run_refuses_and_removes_stale_probabilities(
    tmp_path: Path,
    geometry_model_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Label-only runs treat prior probability files as stale outputs owned by OUTPUT_FILES."""
    ct_path = tmp_path / "ct.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.diag([6.0] * 3 + [1.0])),
        ct_path,
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale = [out_dir / "probabilities.npz", out_dir / "probabilities.pkl"]
    for path in stale:
        path.write_bytes(b"stale")

    def stub_load(
        _folder: Path, _task_id: int, *, precision: Precision = "source-fp32"
    ) -> _StubPredictor:
        return _StubPredictor()

    monkeypatch.setattr(engine, "load_predictor", stub_load)
    with pytest.raises(InvalidInputError):
        run(
            image_path=ct_path,
            output_dir=out_dir,
            weights_path=geometry_model_root,
            mode="coarse",
            probabilities=False,
            overwrite=False,
        )
    assert all(path.read_bytes() == b"stale" for path in stale)

    result = run(
        image_path=ct_path,
        output_dir=out_dir,
        weights_path=geometry_model_root,
        mode="coarse",
        classes=["spleen"],
        probabilities=False,
        overwrite=True,
    )
    assert Path(result["outputs"]["mask"]) == (out_dir / "mask.nii.gz").resolve()
    assert all(not path.exists() for path in stale)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32])
@settings(max_examples=12, derandomize=True)
@given(
    shape=st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5)),
    task_ids=st.lists(
        st.sampled_from((291, 292, 293, 294, 295, 297, 298, 300)), min_size=1, max_size=4
    ),
)
def test_merge_part_matches_reference_priority_and_is_atomic_on_error(
    shape: tuple[int, int, int],
    order: Literal["C", "F"],
    dtype: type[np.uint8] | type[np.int16] | type[np.int32],
    task_ids: list[int],
) -> None:
    """Later nonzero parts overwrite earlier ones, background stays, errors keep combined intact."""
    rng = np.random.default_rng(sum(shape) + len(task_ids))
    combined = np.zeros(shape, dtype=np.uint8, order=order)
    expected = np.zeros(shape, dtype=np.uint8)
    global_ids = {name: number for number, name in LABELS.items()}

    for task_id in task_ids:
        part = model_labels(task_id)
        max_id = max(part)
        local = np.array(
            rng.integers(0, max_id + 1, size=shape), dtype=dtype, order=order
        )
        # Ensure at least some zeros so background preservation is exercised.
        local.flat[0] = 0
        merge_part(combined, local, task_id)
        for idx, value in np.ndenumerate(local):
            val = int(value)
            if val != 0:
                expected[idx] = global_ids[part[val]] if task_id in PART_LABELS else val
    np.testing.assert_array_equal(combined, expected)

    bad_task = task_ids[-1]
    bad_val = -1 if dtype is not np.uint8 else max(model_labels(bad_task)) + 1
    bad_local = np.zeros(shape, dtype=dtype, order=order)
    bad_local.flat[-1] = bad_val
    before = combined.copy()
    with pytest.raises(ModelExecutionError):
        merge_part(combined, bad_local, bad_task)
    np.testing.assert_array_equal(combined, before)


def test_run_batch_validates_all_inputs_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ct_data: NDArray[np.float32],
) -> None:
    """Reject a bad later batch input before triggering any weights download."""

    def download(model_id: str, **options: object) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before validating all inputs")

    monkeypatch.setattr("medmlx_core.weights.weights_dir", download)
    first = tmp_path / "first.nii.gz"
    save_nifti(nib.Nifti1Image(ct_data[200:208, 200:208, 40:48].astype(np.int16), np.eye(4)), first)
    second = tmp_path / "missing.nii.gz"
    with pytest.raises(InvalidInputError):
        run_batch(
            image_paths=[first, second],
            output_dirs=[tmp_path / "out1", tmp_path / "out2"],
            weights_path=None,
            mode="fast",
        )


PARTS = ["291", "292", "293", "294", "295"]


@pytest.mark.parametrize(("options", "folders"), [
    ({"mode": "fast"}, ["297"]),
    ({"mode": "coarse"}, ["298"]),
    ({}, PARTS),
    ({"model_part": "organs"}, ["291"]),
    ({"body_seg": True}, ["300", *PARTS]),
    ({"roi_subset": ["liver"]}, ["298", "291"]),
    ({"roi_subset": ["liver"], "robust_crop": True}, ["297", "291"]),
    ({"roi_subset": ["liver"], "robust_crop": True, "mode": "fast"}, ["297"]),
])
def test_runs_download_only_the_models_they_use(
    tmp_path: Path, model_root: Path, monkeypatch: pytest.MonkeyPatch, ct_data: NDArray[np.float32],
    options: dict[str, object], folders: list[str],
) -> None:
    """One-shot runs, loaded models and readiness checks agree on the folders."""
    requested: list[list[str]] = []

    class Stop(Exception):
        pass

    def download(model_id: str, *, folders: list[str]) -> NoReturn:
        assert model_id == "totalsegmentator"
        requested.append(folders)
        raise Stop

    monkeypatch.setattr("medmlx_core.weights.weights_dir", download)
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "cache"))
    image = tmp_path / "ct.nii.gz"
    save_nifti(nib.Nifti1Image(ct_data[200:208, 200:208, 40:48].astype(np.int16), np.eye(4)), image)
    arguments = {"image_path": image, "output_dir": tmp_path / "out", **options}
    with pytest.raises(Stop):
        cast(Callable[..., object], run)(**arguments)
    with medmlx.load_model() as model, pytest.raises(Stop):
        cast(Callable[..., object], model.run)(**arguments)
    assert requested == [folders, folders]

    missing = medmlx.missing_cached_files(arguments=arguments)
    assert list(dict.fromkeys(name.partition("/")[0] for name in missing)) == folders
    local = {**arguments, "weights_path": model_root}
    assert medmlx.missing_cached_files(arguments=local) == ()
    (model_root / folders[-1] / "plans.json").unlink()
    assert medmlx.missing_cached_files(arguments=local) == (
        (model_root / folders[-1] / "plans.json").as_posix(),
    )


def test_local_dataset_only_satisfies_its_own_task(model_root: Path) -> None:
    organs = model_root / "291"
    local = {"weights_path": organs}
    assert medmlx.missing_cached_files(arguments={**local, "model_part": "organs"}) == ()
    assert medmlx.missing_cached_files(arguments=local)
    assert medmlx.missing_cached_files(arguments={**local, "mode": "fast"})
    (organs / "fold_0/checkpoint_final/weights.safetensors").write_bytes(b"")
    assert medmlx.missing_cached_files(arguments={**local, "model_part": "organs"})
    missing = medmlx.missing_cached_files(arguments=local)
    assert len(set(missing)) == len(missing)
    assert (organs / "292/plans.json").as_posix() in missing


def test_run_batch_downloads_only_the_models_it_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ct_data: NDArray[np.float32],
) -> None:
    requested: list[list[str]] = []

    def download(model_id: str, *, folders: list[str]) -> NoReturn:
        requested.append(folders)
        raise AssetNotReadyError(model_id)

    monkeypatch.setattr("medmlx_core.weights.weights_dir", download)
    image = tmp_path / "ct.nii.gz"
    save_nifti(nib.Nifti1Image(ct_data[200:208, 200:208, 40:48].astype(np.int16), np.eye(4)), image)
    with pytest.raises(AssetNotReadyError):
        run_batch(image_paths=[image], output_dirs=[tmp_path / "out"], mode="fast")
    assert requested == [["297"]]


def test_loaded_model_asks_for_each_mode_once(
    tmp_path: Path, model_root: Path, monkeypatch: pytest.MonkeyPatch, ct_data: NDArray[np.float32],
) -> None:
    """Later CTs reuse the resolved weights and record the pinned commit."""
    requested: list[list[str]] = []
    revisions: list[str | None] = []

    def download(model_id: str, *, folders: list[str]) -> Path:
        requested.append(folders)
        return model_root

    def segment(
        request: object, targets: object, folder: Path, revision: str | None, *args: object,
        **options: object,
    ) -> None:
        assert folder == model_root
        revisions.append(revision)

    monkeypatch.setattr("medmlx_core.weights.weights_dir", download)
    monkeypatch.setattr(medmlx, "_segment", segment)
    image = tmp_path / "ct.nii.gz"
    save_nifti(nib.Nifti1Image(ct_data[200:208, 200:208, 40:48].astype(np.int16), np.eye(4)), image)
    modes: tuple[Mode, ...] = ("fast", "fast", "coarse")
    with medmlx.load_model() as model:
        for index, mode in enumerate(modes):
            model.run(image_path=image, output_dir=tmp_path / str(index), mode=mode)
    assert requested == [["297"], ["298"]]
    assert revisions == [pinned_revision("totalsegmentator")] * 3


def test_loaded_model_refuses_a_missing_weights_path_before_any_ct(tmp_path: Path) -> None:
    with pytest.raises(AssetNotReadyError, match="does not exist"):
        medmlx.load_model(weights_path=tmp_path / "absent")


def test_clean_body_and_localization_mask_match_upstream_thresholds() -> None:
    """Keep largest 6-connected trunk, filter extremities <= 50,000 mm^3, and mask ROIs."""
    labels = np.zeros((10, 10, 10), dtype=np.uint8)
    # Two disconnected trunk (1) components: size 3 (first) and size 4 (second)
    labels[0, 0, 0:3] = 1
    labels[5, 5, 5:9] = 1
    # Two extremity (2) components on 6 mm grid (216 mm^3/voxel): 231 <= 50000/216, 232 > 50000/216
    labels[1, :, :] = 2  # 100 voxels = 21,600 mm^3 -> removed
    big = np.zeros((10, 10, 10), dtype=np.uint8)
    big[6:9, 0:8, 0:10] = 2  # 240 voxels = 51,840 mm^3 -> kept
    labels = np.where(big == 2, 2, labels).astype(np.uint8)
    # Re-stamp trunk so disjoint
    labels[0, 0, 0:3] = 1
    labels[5, 5, 5:9] = 1

    cleaned = clean_body(labels, (6.0, 6.0, 6.0))
    assert np.count_nonzero(cleaned == 1) == 4
    assert np.all(cleaned[5, 5, 5:9] == 1)
    assert np.all(cleaned[1, :, :] == 0)
    assert np.count_nonzero(cleaned == 2) == 240

    mask = localization_mask(cleaned, {2})
    np.testing.assert_array_equal(mask, cleaned == 2)
    all_fg = localization_mask(cleaned, None)
    np.testing.assert_array_equal(all_fg, cleaned > 0)


def test_force_split_with_probabilities_rejected_before_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject force_split with probabilities at public boundaries before any scan or weights I/O."""

    def fail_download(model_id: str, **_options: object) -> NoReturn:
        raise AssertionError(f"downloaded {model_id} before rejecting force_split+probabilities")

    def fail_read(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("read scan before rejecting force_split+probabilities")

    monkeypatch.setattr("medmlx_core.weights.weights_dir", fail_download)
    monkeypatch.setattr("totalsegmentator_mlx.pipeline.read_volume", fail_read)

    with pytest.raises(InvalidInputError, match="force_split"):
        medmlx.validate_arguments(
            mode="fast",
            model_part=None,
            classes=None,
            roi_subset=None,
            robust_crop=False,
            body_seg=False,
            force_split=True,
            probabilities=True,
            precision="source-fp32",
        )

    with pytest.raises(InvalidInputError, match="force_split"):
        run(
            image_path=tmp_path / "missing.nii.gz",
            output_dir=tmp_path / "out",
            weights_path=None,
            mode="fast",
            force_split=True,
            probabilities=True,
        )


def test_model_part_publishes_part_global_labels(
    tmp_path: Path,
    geometry_model_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """model_part='ribs' remaps local IDs to global IDs and publishes only that part's labels."""
    ribs_local = model_labels(295)
    expected_ribs = {
        number: name for number, name in LABELS.items() if name in ribs_local.values()
    }
    first_rib_name = ribs_local[1]
    first_rib_global = next(
        number for number, name in LABELS.items() if name == first_rib_name
    )
    second_rib_name = ribs_local[2]
    second_rib_global = next(
        number for number, name in LABELS.items() if name == second_rib_name
    )

    ct_path = tmp_path / "ct.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.diag([1.5] * 3 + [1.0])),
        ct_path,
    )

    def stub_load(
        _folder: Path, _task_id: int, *, precision: Precision = "source-fp32"
    ) -> _StubPredictor:
        return _StubPredictor()

    monkeypatch.setattr(engine, "load_predictor", stub_load)

    full_part = run(
        image_path=ct_path,
        output_dir=tmp_path / "ribs_all",
        weights_path=geometry_model_root,
        mode="standard",
        model_part="ribs",
    )
    full_mask = np.asanyarray(load_nifti(full_part["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert np.all(full_mask == first_rib_global)
    full_labels = full_part["artifacts"]["mask"].get("labels")
    assert full_labels is not None
    assert {entry["value"]: entry["name"] for entry in full_labels} == expected_ribs

    filtered_keep = run(
        image_path=ct_path,
        output_dir=tmp_path / "ribs_keep",
        weights_path=geometry_model_root,
        mode="standard",
        model_part="ribs",
        classes=[first_rib_name],
    )
    keep_mask = np.asanyarray(load_nifti(filtered_keep["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert np.all(keep_mask == first_rib_global)
    keep_labels = filtered_keep["artifacts"]["mask"].get("labels")
    assert keep_labels is not None
    assert {entry["value"]: entry["name"] for entry in keep_labels} == {
        first_rib_global: first_rib_name
    }

    filtered_drop = run(
        image_path=ct_path,
        output_dir=tmp_path / "ribs_drop",
        weights_path=geometry_model_root,
        mode="standard",
        model_part="ribs",
        classes=[second_rib_name],
    )
    drop_mask = np.asanyarray(load_nifti(filtered_drop["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert np.all(drop_mask == 0)
    drop_labels = filtered_drop["artifacts"]["mask"].get("labels")
    assert drop_labels is not None
    assert {entry["value"]: entry["name"] for entry in drop_labels} == {
        second_rib_global: second_rib_name
    }


@pytest.mark.parametrize(
    ("classes", "loaded", "kept"),
    [
        (["rib_left_1"], [295], True),
        (["heart", "gluteus_maximus_left"], [293, 294, 295], False),
        (["spleen", "rib_left_1"], [291, 292, 293, 294, 295], True),
    ],
)
def test_class_filter_skips_only_leading_parts(
    tmp_path: Path,
    geometry_model_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    classes: list[str],
    loaded: list[int],
    kept: bool,
) -> None:
    """Run every part after the first kept label, since later parts can overwrite it."""
    ct_path = tmp_path / "ct.nii.gz"
    save_nifti(
        nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.diag([1.5] * 3 + [1.0])),
        ct_path,
    )
    calls: list[int] = []

    def stub_load(
        _folder: Path, task_id: int, *, precision: Precision = "source-fp32"
    ) -> _StubPredictor:
        calls.append(task_id)
        return _StubPredictor()

    monkeypatch.setattr(engine, "load_predictor", stub_load)
    result = run(
        image_path=ct_path, output_dir=tmp_path / "out", weights_path=geometry_model_root,
        mode="standard", classes=classes,
    )
    assert calls == loaded
    # Every stub predicts its first local label; the ribs part writes last.
    rib = next(number for number, name in LABELS.items() if name == "rib_left_1")
    mask = np.asanyarray(load_nifti(result["outputs"]["mask"]).dataobj, dtype=np.uint8)
    assert np.all(mask == (rib if kept else 0))
