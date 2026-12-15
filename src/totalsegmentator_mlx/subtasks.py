"""Apache-2.0 TotalSegmentator v2 MR and CT subtasks for MedMLX.

Importing this module does not import MLX or the nnunet-mlx engine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal, TypedDict

import nibabel as nib
import numpy as np
from medmlx_core.declarations import ImageInput, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.outputs import Artifact, OutputLabel, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.postprocess import binary_mask_slices
from medmlx_core.runtime import import_mlx
from medmlx_core.timing import measure_stage
from medmlx_core.volumes import read_volume
from medmlx_core.weights import model_folder as cached_model_folder
from medmlx_core.weights import weights_revision
from numpy.typing import NDArray

from totalsegmentator_mlx.geometry import (
    Labels,
    canonical_ct,
    load_ct,
    restore_labels,
    source_labels,
)
from totalsegmentator_mlx.imageio import spatial_affine
from totalsegmentator_mlx.localization import ROI_MARGIN_MM, localization_mask
from totalsegmentator_mlx.models import (
    MODES,
    PRECISION,
    PRECISIONS,
    SOURCE_PROFILE,
    Mode,
    Precision,
    check_precision,
    model_folder,
    read_object,
)
from totalsegmentator_mlx.output import add_label_table
from totalsegmentator_mlx.resampling import cubic_zoom

if TYPE_CHECKING:
    from nnunet_mlx import ModelFolderPredictor

SUBTASK_SOURCE_PROFILE = "nnunet-v2.8.1-default"
_SUBTASK_LOCK = RLock()

MR_LABELS: dict[int, str] = {
    1: "spleen",
    2: "kidney_right",
    3: "kidney_left",
    4: "gallbladder",
    5: "liver",
    6: "stomach",
    7: "pancreas",
    8: "adrenal_gland_right",
    9: "adrenal_gland_left",
    10: "lung_left",
    11: "lung_right",
    12: "esophagus",
    13: "small_bowel",
    14: "duodenum",
    15: "colon",
    16: "urinary_bladder",
    17: "prostate",
    18: "sacrum",
    19: "vertebrae",
    20: "intervertebral_discs",
    21: "spinal_cord",
    22: "heart",
    23: "aorta",
    24: "inferior_vena_cava",
    25: "portal_vein_and_splenic_vein",
    26: "iliac_artery_left",
    27: "iliac_artery_right",
    28: "iliac_vena_left",
    29: "iliac_vena_right",
    30: "humerus_left",
    31: "humerus_right",
    32: "scapula_left",
    33: "scapula_right",
    34: "clavicula_left",
    35: "clavicula_right",
    36: "femur_left",
    37: "femur_right",
    38: "hip_left",
    39: "hip_right",
    40: "gluteus_maximus_left",
    41: "gluteus_maximus_right",
    42: "gluteus_medius_left",
    43: "gluteus_medius_right",
    44: "gluteus_minimus_left",
    45: "gluteus_minimus_right",
    46: "autochthon_left",
    47: "autochthon_right",
    48: "iliopsoas_left",
    49: "iliopsoas_right",
    50: "brain",
}
_MR_PART_LABELS: dict[int, dict[int, str]] = {
    850: {i: MR_LABELS[i] for i in range(1, 30)},
    851: {i - 29: MR_LABELS[i] for i in range(30, 51)},
}
_MR_QUALITY_MODELS: dict[str, int] = {"fast": 852, "coarse": 853}

LIVER_SEGMENT_LABELS: dict[int, str] = {i: f"liver_segment_{i}" for i in range(1, 9)}
VERTEBRAE_MR_LABELS: dict[int, str] = {
    1: "sacrum",
    2: "vertebrae_L5",
    3: "vertebrae_L4",
    4: "vertebrae_L3",
    5: "vertebrae_L2",
    6: "vertebrae_L1",
    7: "vertebrae_T12",
    8: "vertebrae_T11",
    9: "vertebrae_T10",
    10: "vertebrae_T9",
    11: "vertebrae_T8",
    12: "vertebrae_T7",
    13: "vertebrae_T6",
    14: "vertebrae_T5",
    15: "vertebrae_T4",
    16: "vertebrae_T3",
    17: "vertebrae_T2",
    18: "vertebrae_T1",
    19: "vertebrae_C7",
    20: "vertebrae_C6",
    21: "vertebrae_C5",
    22: "vertebrae_C4",
    23: "vertebrae_C3",
    24: "vertebrae_C2",
    25: "vertebrae_C1",
}
PLEURAL_EFFUSION_LABELS: dict[int, str] = {
    1: "lung_pleural",
    2: "pleural_effusion",
    3: "pericardial_effusion",
}
KIDNEY_CYST_LABELS: dict[int, str] = {
    1: "kidney_cyst_left",
    2: "kidney_cyst_right",
}
TRUNK_CAVITY_LABELS: dict[int, str] = {
    1: "abdominal_cavity",
    2: "thoracic_cavity",
    3: "pericardium",
    4: "mediastinum",
}


class SubtaskDetails(TypedDict):
    """Run metadata returned in ``RunResult["details"]`` for TotalSegmentator subtasks."""

    weights_revision: str | None
    backend: Literal["metal"]
    task: str
    mode: str
    source_profile: str
    precision: Precision
    folds: list[int]
    labels: list[OutputLabel]


type SubtaskRunResult = _RunResult[SubtaskDetails]


@dataclass(frozen=True, slots=True)
class SubtaskSpec:
    """Declarative specification for one Apache-2.0 TotalSegmentator subtask."""

    model_id: str
    task_name: str
    label: str
    summary: str
    modality: Literal["CT", "MRI"]
    channel_name: Literal["CT", "MR"]
    example: str
    task_ids: tuple[int, ...]
    configuration: str
    spacing_xyz: tuple[float, float, float] | None
    step_fraction: float
    labels: Mapping[int, str]
    dataset_labels: Mapping[int, Mapping[str, int]]
    peak_memory_gb: float
    crop_task_id: int | None = None
    crop_channel_name: Literal["CT", "MR"] | None = None
    crop_spacing: float = 6.0
    crop_roi_ids: frozenset[int] = frozenset()
    crop_margin_mm: float = 10.0
    label_remaps: Mapping[int, Mapping[int, int]] | None = None


def _expected_labels_from_map(labels: Mapping[int, str]) -> dict[str, int]:
    return {"background": 0, **{name: number for number, name in labels.items()}}


def _image_requirement(modality: Literal["CT", "MRI"]) -> ImageInput:
    if modality == "CT":
        return {"modality": "CT", "units": "HU"}
    return {"modality": "MRI"}


def _declaration(
    spec: SubtaskSpec,
    *,
    run_symbol: str,
    cohort_symbol: str,
) -> ModelDeclaration:
    return {
        "id": spec.model_id,
        "label": spec.label,
        "task": "segmentation",
        "run": f"{__name__}:{run_symbol}",
        "cohort": f"{__name__}:{cohort_symbol}",
        "input_requirements": [{"images": {"image_path": _image_requirement(spec.modality)}}],
        "peak_memory_gb": spec.peak_memory_gb,
        "summary": spec.summary,
        "labels": {str(number): name for number, name in spec.labels.items()},
        "example_arguments": {
            "image_path": spec.example,
            "output_dir": f"{spec.model_id}_out",
        },
    }


def task_declaration(base: ModelDeclaration, module_name: str) -> ModelDeclaration:
    """Return a copy of ``base`` wired to ``module_name``'s ``run`` and ``load_model``."""
    declaration: ModelDeclaration = base.copy()
    declaration["run"] = f"{module_name}:run"
    declaration["cohort"] = f"{module_name}:load_model"
    return declaration


def _preserve_float_mri(image: nib.Nifti1Image, modality: Literal["CT", "MRI"]) -> bool:
    if modality != "MRI":
        return False
    arr = np.asanyarray(image.dataobj)
    if arr.dtype.kind != "f":
        return False
    span = float(np.max(arr) - np.min(arr)) if arr.size else 0.0
    return span <= 50.0


def _resample_image(
    canonical: nib.Nifti1Image,
    target_spacing: tuple[float, float, float],
    *,
    preserve_float: bool,
) -> nib.Nifti1Image:
    spacing = np.asarray(canonical.header.get_zooms()[:3], dtype=np.float64)
    target = np.asarray(target_spacing, dtype=np.float64)
    factors = spacing / target
    shape = np.rint(np.asarray(canonical.shape) * factors)
    if np.any(shape < 1):
        raise InvalidInputError(
            f"Image field of view is too small for the {target_spacing} mm model grid"
        )
    data = np.asanyarray(canonical.dataobj)
    if np.allclose(spacing, target, rtol=0.0, atol=1e-6):
        staged: NDArray[np.float32] | NDArray[np.int32] = (
            data.astype(np.float32) if preserve_float else data.astype(np.int32)
        )
    elif preserve_float:
        staged = cubic_zoom(data, factors, truncate=False).astype(np.float32)
    else:
        staged = cubic_zoom(data, factors, truncate=True)
    affine = np.array(canonical.affine, copy=True)
    affine[:3, :3] /= factors
    return nib.Nifti1Image(staged, affine)


def _crop_volume(
    source: nib.Nifti1Image,
    mask: NDArray[np.bool_],
    margin_mm: float,
    *,
    preserve_float: bool,
) -> tuple[nib.Nifti1Image, tuple[slice, slice, slice]]:
    affine = spatial_affine(source)
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    margin = (np.full(3, margin_mm) / zooms).astype(int)
    bounds = binary_mask_slices(mask)
    if bounds is None:
        raise IndexError("Cannot crop image to an empty mask")
    lower = [max(0, s.start - pad) for s, pad in zip(bounds, margin, strict=True)]
    upper = [
        min(size, s.stop + pad) for s, pad, size in zip(bounds, margin, mask.shape, strict=True)
    ]
    box = (slice(lower[0], upper[0]), slice(lower[1], upper[1]), slice(lower[2], upper[2]))
    raw = np.asanyarray(source.dataobj)[box]
    values = raw.astype(np.float32) if preserve_float else raw.astype(np.int32)
    shifted = np.array(affine, dtype=np.float64, copy=True)
    shifted[:3, 3] = (shifted @ np.array([*lower, 1], dtype=np.float64))[:3]
    return nib.Nifti1Image(values, shifted), box


def _validate_subtask_folder(
    root: Path,
    task_id: int,
    *,
    channel_name: Literal["CT", "MR"],
    expected_labels: Mapping[str, int] | None,
) -> Path:
    folder = model_folder(root, task_id)
    plans = read_object(folder / "plans.json")
    dataset = read_object(folder / "dataset.json")
    if (
        str(plans.get("dataset_name", "")).split("_")[0] != f"Dataset{task_id}"
        or dataset.get("channel_names") != {"0": channel_name}
        or (expected_labels is not None and dataset.get("labels") != dict(expected_labels))
    ):
        raise AssetNotReadyError(
            f"Model folder {folder} must match Dataset{task_id} ({channel_name})"
        )
    checkpoint = folder / "fold_0" / "checkpoint_final"
    for name in ("state.json", "weights.safetensors"):
        path = checkpoint / name
        if not path.is_file():
            raise AssetNotReadyError(f"Converted fold-0 checkpoint file is missing: {path}")
    return folder


class _SubtaskNetworks:
    """Fold-0 Metal predictors for TotalSegmentator subtasks."""

    def __init__(self, *, retain: bool, precision: Precision) -> None:
        self._retain = retain
        self._precision: Precision = precision
        self._loaded: dict[tuple[Path, str, float], ModelFolderPredictor] = {}

    def predict(
        self,
        image: nib.Nifti1Image,
        folder: Path,
        *,
        task_id: int,
        configuration: str,
        step_fraction: float,
    ) -> Labels:
        from nnunet_mlx import ModelFolderPredictor, load_model_bundle
        from nnunet_mlx.runtime import runtime_info

        if self._precision not in PRECISIONS:
            raise ModelExecutionError(f"Unsupported inference precision {self._precision!r}")
        if runtime_info().backend != "metal":
            raise ModelExecutionError("TotalSegmentator requires an Apple Metal GPU")
        profile = SOURCE_PROFILE if task_id in (297, 298) else SUBTASK_SOURCE_PROFILE
        key = (folder.resolve(), configuration, step_fraction)
        with _SUBTASK_LOCK:
            predictor = self._loaded.get(key)
            if predictor is None:
                with measure_stage("loading"):
                    bundle = load_model_bundle(
                        folder,
                        configuration=configuration,
                        folds=[0],
                        source_profile=profile,
                        precision=self._precision,
                    )
                    if bundle.mirroring_axes:
                        bundle = replace(bundle, mirroring_axes=())
                    predictor = ModelFolderPredictor(
                        bundle,
                        step_fraction=step_fraction,
                        compile_models=False,
                        accumulation="nnunet-fp16",
                    )
                if self._retain:
                    self._loaded[key] = predictor
            try:
                with measure_stage("inference"):
                    predicted = predictor.predict_nifti(image)
                return np.asanyarray(predicted.dataobj, dtype=np.uint8)
            finally:
                if not self._retain:
                    self._loaded.pop(key, None)
                    _clear_mlx()

    def close(self) -> None:
        with _SUBTASK_LOCK:
            self._loaded.clear()
            _clear_mlx()


def _clear_mlx() -> None:
    import sys

    if "mlx.core" in sys.modules:
        import mlx.core as mx

        mx.clear_cache()


def _apply_remap(local: Labels, remap: Mapping[int, int] | None) -> Labels:
    if remap is None:
        return local
    max_key = max(int(local.max()) if local.size else 0, max(remap, default=0))
    lut = np.zeros(max_key + 1, dtype=np.uint8)
    for src, dst in remap.items():
        lut[src] = dst
    return lut[local]


def _segment_single_grid(
    source: nib.Nifti1Image,
    root: Path,
    task_ids: tuple[int, ...],
    networks: _SubtaskNetworks,
    *,
    configuration: str,
    spacing_xyz: tuple[float, float, float] | None,
    step_fraction: float,
    preserve_float: bool,
    remaps: Mapping[int, Mapping[int, int]] | None,
) -> nib.Nifti1Image:
    canonical = canonical_ct(source)
    prepared = (
        canonical
        if spacing_xyz is None
        else _resample_image(canonical, spacing_xyz, preserve_float=preserve_float)
    )
    combined = np.zeros(prepared.shape, dtype=np.uint8, order="F")
    for task_id in task_ids:
        folder = model_folder(root, task_id)
        local = networks.predict(
            prepared,
            folder,
            task_id=task_id,
            configuration=configuration,
            step_fraction=step_fraction,
        )
        mapped = _apply_remap(local, None if remaps is None else remaps.get(task_id))
        mask = mapped != 0
        combined[mask] = mapped[mask]
    return restore_labels(combined, canonical, source)


def _publish_subtask(
    labels: nib.Nifti1Image,
    targets: dict[str, Path],
    selected: Mapping[int, str],
    all_labels: Mapping[int, str],
    *,
    task_name: str,
    mode: str,
    revision: str | None,
    precision: Precision,
) -> SubtaskRunResult:
    from totalsegmentator_mlx.imageio import save_nifti

    add_label_table(labels, selected)
    with measure_stage("writing"):
        publish({targets["mask"]: lambda path: save_nifti(labels, path)})
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[{"value": number, "name": name} for number, name in selected.items()],
        )
    }
    return {
        "outputs": {"mask": targets["mask"].as_posix()},
        "artifacts": artifacts,
        "details": {
            "weights_revision": revision,
            "backend": "metal",
            "task": task_name,
            "mode": mode,
            "source_profile": SUBTASK_SOURCE_PROFILE,
            "precision": precision,
            "folds": [0],
            "labels": [{"name": name, "value": number} for number, name in all_labels.items()],
        },
    }


def _check_input_and_targets(
    image_path: PathLike,
    output_dir: PathLike,
    *,
    overwrite: bool,
) -> tuple[nib.Nifti1Image, dict[str, Path]]:
    image = input_file("image_path", image_path)
    if not image.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"image_path must be a .nii or .nii.gz file: {image}")
    with measure_stage("preprocessing"):
        volume = read_volume(image, role="image_path", dtype=None)
    targets = output_targets(
        output_dir, {"mask": "mask.nii.gz"}, overwrite=overwrite, inputs=[image]
    )
    return load_ct(volume), targets


def _run_spec_with_networks(
    spec: SubtaskSpec,
    source: nib.Nifti1Image,
    targets: dict[str, Path],
    root: Path,
    revision: str | None,
    networks: _SubtaskNetworks,
    *,
    precision: Precision,
) -> SubtaskRunResult:
    if spec.crop_task_id is not None:
        crop_ch = spec.crop_channel_name or spec.channel_name
        _validate_subtask_folder(
            root, spec.crop_task_id, channel_name=crop_ch, expected_labels=None
        )
    for task_id in spec.task_ids:
        _validate_subtask_folder(
            root,
            task_id,
            channel_name=spec.channel_name,
            expected_labels=spec.dataset_labels[task_id],
        )

    preserve_float = _preserve_float_mri(source, spec.modality)
    if spec.crop_task_id is None:
        result = _segment_single_grid(
            source,
            root,
            spec.task_ids,
            networks,
            configuration=spec.configuration,
            spacing_xyz=spec.spacing_xyz,
            step_fraction=spec.step_fraction,
            preserve_float=preserve_float,
            remaps=spec.label_remaps,
        )
    else:
        crop_step = 0.8 if spec.crop_task_id in (297, 298, 852, 853) else 0.5
        rough = _segment_single_grid(
            source,
            root,
            (spec.crop_task_id,),
            networks,
            configuration="3d_fullres",
            spacing_xyz=(spec.crop_spacing, spec.crop_spacing, spec.crop_spacing),
            step_fraction=crop_step,
            preserve_float=preserve_float,
            remaps=None,
        )
        mask = localization_mask(np.asanyarray(rough.dataobj), set(spec.crop_roi_ids))
        if not mask.any():
            result = nib.Nifti1Image(np.zeros(source.shape, dtype=np.uint8), source.affine)
        else:
            cropped, box = _crop_volume(
                source, mask, spec.crop_margin_mm, preserve_float=preserve_float
            )
            part = _segment_single_grid(
                cropped,
                root,
                spec.task_ids,
                networks,
                configuration=spec.configuration,
                spacing_xyz=spec.spacing_xyz,
                step_fraction=spec.step_fraction,
                preserve_float=preserve_float,
                remaps=spec.label_remaps,
            )
            full = np.zeros(source.shape, dtype=np.uint8)
            full[box] = np.asanyarray(part.dataobj)
            result = source_labels(full, source)

    return _publish_subtask(
        result,
        targets,
        spec.labels,
        spec.labels,
        task_name=spec.task_name,
        mode="standard",
        revision=revision,
        precision=precision,
    )


class SubtaskModel:
    """Reusable TotalSegmentator subtask model keeping Metal weights resident across scans."""

    def __init__(
        self,
        spec: SubtaskSpec,
        *,
        weights_path: PathLike | None = None,
        precision: Precision = PRECISION,
    ) -> None:
        check_precision(precision)
        self._spec = spec
        self._precision: Precision = precision
        if weights_path is None:
            import_mlx()
        self._folder = cached_model_folder(spec.model_id, weights_path)
        self._revision = weights_revision(self._folder)
        self._networks: _SubtaskNetworks | None = _SubtaskNetworks(retain=True, precision=precision)

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        overwrite: bool = False,
    ) -> SubtaskRunResult:
        """Segment one scan with the loaded subtask networks."""
        networks = self._networks
        if networks is None:
            raise RuntimeError(f"{self._spec.label} model is closed")
        source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
        return _run_spec_with_networks(
            self._spec, source, targets, self._folder, self._revision, networks,
            precision=self._precision,
        )

    def close(self) -> None:
        """Release retained networks and MLX cache."""
        if self._networks is not None:
            self._networks.close()
            self._networks = None

    def __enter__(self) -> SubtaskModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _select_mr_labels(names: Sequence[str] | None) -> dict[int, str]:
    if names is None:
        return dict(MR_LABELS)
    if isinstance(names, str) or not names or set(names) - set(MR_LABELS.values()):
        raise InvalidInputError("Choose canonical TotalSegmentator MRI structure names")
    return {number: name for number, name in MR_LABELS.items() if name in names}


def _mr_task_ids(mode: Mode, roi: Mapping[int, str] | None) -> tuple[int, ...]:
    if mode not in MODES:
        raise InvalidInputError(f"mode must be one of {', '.join(MODES)}")
    if mode != "standard":
        return (_MR_QUALITY_MODELS[mode],)
    if roi is None:
        return (850, 851)
    names = set(roi.values())
    return tuple(tid for tid in (850, 851) if names & set(_MR_PART_LABELS[tid].values()))


def _run_mr_with_networks(
    source: nib.Nifti1Image,
    targets: dict[str, Path],
    root: Path,
    revision: str | None,
    networks: _SubtaskNetworks,
    *,
    mode: Mode,
    classes: Sequence[str] | None,
    roi_subset: Sequence[str] | None,
    precision: Precision,
) -> SubtaskRunResult:
    if roi_subset is not None and classes is not None:
        raise InvalidInputError("roi_subset cannot be combined with classes")
    roi = None if roi_subset is None else _select_mr_labels(roi_subset)
    selected = roi if roi is not None else _select_mr_labels(classes)
    task_ids = _mr_task_ids(mode, roi)
    spacing = 1.5 if mode == "standard" else (3.0 if mode == "fast" else 6.0)
    part_remaps: dict[int, dict[int, int]] = {
        850: {i: i for i in range(1, 30)},
        851: {i - 29: i for i in range(30, 51)},
    }
    expected_map: dict[int, dict[str, int]] = {
        850: _expected_labels_from_map(_MR_PART_LABELS[850]),
        851: _expected_labels_from_map(_MR_PART_LABELS[851]),
        852: _expected_labels_from_map(MR_LABELS),
        853: _expected_labels_from_map(MR_LABELS),
    }
    if roi is not None:
        _validate_subtask_folder(root, 852, channel_name="MR", expected_labels=expected_map[852])
    for tid in task_ids:
        _validate_subtask_folder(root, tid, channel_name="MR", expected_labels=expected_map[tid])

    preserve_float = _preserve_float_mri(source, "MRI")
    if roi is None:
        result = _segment_single_grid(
            source, root, task_ids, networks, configuration="3d_fullres",
            spacing_xyz=(spacing, spacing, spacing), step_fraction=0.8,
            preserve_float=preserve_float, remaps=part_remaps if mode == "standard" else None,
        )
    else:
        rough = _segment_single_grid(
            source, root, (852,), networks, configuration="3d_fullres",
            spacing_xyz=(3.0, 3.0, 3.0), step_fraction=0.8,
            preserve_float=preserve_float, remaps=None,
        )
        mask = localization_mask(np.asanyarray(rough.dataobj), set(roi))
        if not mask.any():
            result = nib.Nifti1Image(np.zeros(source.shape, dtype=np.uint8), source.affine)
        else:
            cropped, box = _crop_volume(source, mask, ROI_MARGIN_MM, preserve_float=preserve_float)
            part = _segment_single_grid(
                cropped, root, task_ids, networks, configuration="3d_fullres",
                spacing_xyz=(spacing, spacing, spacing), step_fraction=0.8,
                preserve_float=preserve_float, remaps=part_remaps if mode == "standard" else None,
            )
            full = np.zeros(source.shape, dtype=np.uint8)
            full[box] = np.asanyarray(part.dataobj)
            result = source_labels(full, source)

    if roi is not None or classes is not None:
        values = np.asanyarray(result.dataobj)
        lookup = np.zeros(256, dtype=np.uint8)
        indices = np.fromiter(selected, dtype=np.uint8, count=len(selected))
        lookup[indices] = indices
        result = nib.Nifti1Image(lookup[values], result.affine, result.header)

    return _publish_subtask(
        result, targets, selected, MR_LABELS,
        task_name="total_mr", mode=mode, revision=revision, precision=precision,
    )


class TotalSegmentatorMRModel:
    """TotalSegmentator MRI model keeping networks resident across sequential MRI scans."""

    def __init__(
        self,
        *,
        weights_path: PathLike | None = None,
        precision: Precision = PRECISION,
    ) -> None:
        check_precision(precision)
        self._precision: Precision = precision
        if weights_path is None:
            import_mlx()
        self._folder = cached_model_folder("totalsegmentator-mr", weights_path)
        self._revision = weights_revision(self._folder)
        self._networks: _SubtaskNetworks | None = _SubtaskNetworks(retain=True, precision=precision)

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        classes: Sequence[str] | None = None,
        mode: Mode = "standard",
        roi_subset: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> SubtaskRunResult:
        """Segment one MRI scan with the loaded TotalSegmentator MRI networks."""
        networks = self._networks
        if networks is None:
            raise RuntimeError("TotalSegmentator MRI model is closed")
        source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
        return _run_mr_with_networks(
            source, targets, self._folder, self._revision, networks,
            mode=mode, classes=classes, roi_subset=roi_subset, precision=self._precision,
        )

    def close(self) -> None:
        """Release retained networks and MLX cache."""
        if self._networks is not None:
            self._networks.close()
            self._networks = None

    def __enter__(self) -> TotalSegmentatorMRModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def run_mr(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    classes: Sequence[str] | None = None,
    mode: Mode = "standard",
    roi_subset: Sequence[str] | None = None,
    overwrite: bool = False,
    precision: Precision = PRECISION,
) -> SubtaskRunResult:
    """Segment 50 whole-body structures in MRI with TotalSegmentator ``total_mr``."""
    check_precision(precision)
    source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
    if weights_path is None:
        import_mlx()
    folder = cached_model_folder("totalsegmentator-mr", weights_path)
    networks = _SubtaskNetworks(retain=False, precision=precision)
    try:
        return _run_mr_with_networks(
            source, targets, folder, weights_revision(folder), networks,
            mode=mode, classes=classes, roi_subset=roi_subset, precision=precision,
        )
    finally:
        networks.close()


def load_mr(
    *,
    weights_path: PathLike | None = None,
    precision: Precision = PRECISION,
) -> TotalSegmentatorMRModel:
    """Load TotalSegmentator MRI once to segment a cohort of MRI scans."""
    return TotalSegmentatorMRModel(weights_path=weights_path, precision=precision)


MR_MODEL: ModelDeclaration = {
    "id": "totalsegmentator-mr",
    "label": "TotalSegmentator MRI",
    "task": "segmentation",
    "run": f"{__name__}:run_mr",
    "cohort": f"{__name__}:load_mr",
    "input_requirements": [{"images": {"image_path": {"modality": "MRI"}}}],
    "peak_memory_gb": 2.46,
    "summary": "50 whole-body anatomical structures in MRI (standard, fast or coarse) on Metal.",
    "labels": {str(number): name for number, name in MR_LABELS.items()},
    "example_arguments": {"image_path": "mri.nii.gz", "output_dir": "totalsegmentator_mr_out"},
}


LIVER_SEGMENTS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-liver-segments",
    task_name="liver_segments",
    label="TotalSegmentator liver segments (CT)",
    summary="Eight Couinaud liver segments (I-VIII) on CT with automatic liver cropping.",
    modality="CT",
    channel_name="CT",
    example="ct.nii.gz",
    task_ids=(570,),
    configuration="3d_fullres",
    spacing_xyz=(0.8046879768371582, 0.8046879768371582, 1.5),
    step_fraction=0.5,
    labels=LIVER_SEGMENT_LABELS,
    dataset_labels={570: _expected_labels_from_map(LIVER_SEGMENT_LABELS)},
    peak_memory_gb=2.48,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({5}),
    crop_margin_mm=10.0,
)
LIVER_SEGMENTS_MR_SPEC = SubtaskSpec(
    model_id="totalsegmentator-liver-segments-mr",
    task_name="liver_segments_mr",
    label="TotalSegmentator liver segments (MRI)",
    summary="Eight Couinaud liver segments (I-VIII) on MRI with automatic liver cropping.",
    modality="MRI",
    channel_name="MR",
    example="mri.nii.gz",
    task_ids=(576,),
    configuration="3d_fullres",
    spacing_xyz=(1.1250001788139343, 1.1875, 3.0),
    step_fraction=0.5,
    labels=LIVER_SEGMENT_LABELS,
    dataset_labels={576: _expected_labels_from_map(LIVER_SEGMENT_LABELS)},
    peak_memory_gb=1.80,
    crop_task_id=852,
    crop_channel_name="MR",
    crop_spacing=3.0,
    crop_roi_ids=frozenset({5}),
    crop_margin_mm=10.0,
)
LIVER_LESIONS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-liver-lesions",
    task_name="liver_lesions",
    label="TotalSegmentator liver lesions (CT)",
    summary="Liver lesion segmentation on CT with automatic 3 mm liver cropping.",
    modality="CT",
    channel_name="CT",
    example="ct.nii.gz",
    task_ids=(591,),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels={1: "liver_lesions"},
    dataset_labels={591: {"background": 0, "liver_lesion": 1}},
    peak_memory_gb=2.53,
    crop_task_id=297,
    crop_channel_name="CT",
    crop_spacing=3.0,
    crop_roi_ids=frozenset({5}),
    crop_margin_mm=10.0,
)
LIVER_LESIONS_MR_SPEC = SubtaskSpec(
    model_id="totalsegmentator-liver-lesions-mr",
    task_name="liver_lesions_mr",
    label="TotalSegmentator liver lesions (MRI)",
    summary="Liver lesion segmentation on MRI with automatic 3 mm liver cropping.",
    modality="MRI",
    channel_name="MR",
    example="mri.nii.gz",
    task_ids=(589,),
    configuration="3d_fullres",
    spacing_xyz=(0.8603515625, 0.857421875, 1.0),
    step_fraction=0.5,
    labels={1: "liver_lesions"},
    dataset_labels={589: {"background": 0, "liver_lesion": 1}},
    peak_memory_gb=2.35,
    crop_task_id=852,
    crop_channel_name="MR",
    crop_spacing=3.0,
    crop_roi_ids=frozenset({5}),
    crop_margin_mm=3.0,
)
CEREBRAL_BLEED_SPEC = SubtaskSpec(
    model_id="totalsegmentator-cerebral-bleed",
    task_name="cerebral_bleed",
    label="TotalSegmentator cerebral bleed (CT)",
    summary="Intracerebral hemorrhage segmentation on head CT with automatic brain cropping.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(150,),
    configuration="3d_fullres",
    spacing_xyz=None,
    step_fraction=0.5,
    labels={1: "intracerebral_hemorrhage"},
    dataset_labels={150: {"background": 0, "blood": 1}},
    peak_memory_gb=2.86,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({90}),
    crop_margin_mm=3.0,
)
PLEURAL_EFFUSION_SPEC = SubtaskSpec(
    model_id="totalsegmentator-pleural-effusion",
    task_name="pleural_pericard_effusion",
    label="TotalSegmentator pleural and pericardial effusion (CT)",
    summary="Pleural and pericardial effusion segmentation on chest CT.",
    modality="CT",
    channel_name="CT",
    example="chest_ct.nii.gz",
    task_ids=(315,),
    configuration="3d_fullres",
    spacing_xyz=None,
    step_fraction=0.5,
    labels=PLEURAL_EFFUSION_LABELS,
    dataset_labels={
        315: {"background": 0, "lung": 1, "pleural effusion": 2, "pericardial effusion": 3}
    },
    peak_memory_gb=2.19,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({10, 11, 12, 13, 14}),
    crop_margin_mm=50.0,
)
VERTEBRAE_MR_SPEC = SubtaskSpec(
    model_id="totalsegmentator-vertebrae-mr",
    task_name="vertebrae_mr",
    label="TotalSegmentator vertebrae (MRI)",
    summary="25 individual vertebrae (C1-L5) and sacrum on spine or whole-body MRI.",
    modality="MRI",
    channel_name="MR",
    example="spine_mri.nii.gz",
    task_ids=(756,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels=VERTEBRAE_MR_LABELS,
    dataset_labels={756: _expected_labels_from_map(VERTEBRAE_MR_LABELS)},
    peak_memory_gb=2.44,
)
KIDNEY_CYSTS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-kidney-cysts",
    task_name="kidney_cysts",
    label="TotalSegmentator kidney cysts (CT)",
    summary="Left and right kidney cyst segmentation on CT.",
    modality="CT",
    channel_name="CT",
    example="abdomen_ct.nii.gz",
    task_ids=(789,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels=KIDNEY_CYST_LABELS,
    dataset_labels={
        789: {
            "background": 0,
            "kidney_cyst_left": 1,
            "kidney_cyst_right": 2,
            "kidney_left": 3,
            "kidney_right": 4,
        }
    },
    peak_memory_gb=2.37,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({1, 2, 3, 5, 20}),
    crop_margin_mm=10.0,
    label_remaps={789: {1: 1, 2: 2}},
)
TRUNK_CAVITIES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-trunk-cavities",
    task_name="trunk_cavities",
    label="TotalSegmentator trunk cavities (CT)",
    summary="Abdominal cavity, thoracic cavity, pericardium and mediastinum on CT.",
    modality="CT",
    channel_name="CT",
    example="ct.nii.gz",
    task_ids=(343,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels=TRUNK_CAVITY_LABELS,
    dataset_labels={343: _expected_labels_from_map(TRUNK_CAVITY_LABELS)},
    peak_memory_gb=2.26,
)


def _run_spec(
    spec: SubtaskSpec,
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    overwrite: bool = False,
    precision: Precision = PRECISION,
) -> SubtaskRunResult:
    check_precision(precision)
    source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
    if weights_path is None:
        import_mlx()
    folder = cached_model_folder(spec.model_id, weights_path)
    networks = _SubtaskNetworks(retain=False, precision=precision)
    try:
        return _run_spec_with_networks(
            spec, source, targets, folder, weights_revision(folder), networks, precision=precision
        )
    finally:
        networks.close()


def _make_runner(
    spec: SubtaskSpec,
) -> tuple[
    Callable[..., SubtaskRunResult],
    Callable[..., SubtaskModel],
]:
    def _run(
        *,
        image_path: PathLike,
        output_dir: PathLike,
        weights_path: PathLike | None = None,
        overwrite: bool = False,
        precision: Precision = PRECISION,
    ) -> SubtaskRunResult:
        return _run_spec(
            spec,
            image_path=image_path,
            output_dir=output_dir,
            weights_path=weights_path,
            overwrite=overwrite,
            precision=precision,
        )

    def _load(
        *,
        weights_path: PathLike | None = None,
        precision: Precision = PRECISION,
    ) -> SubtaskModel:
        return SubtaskModel(spec, weights_path=weights_path, precision=precision)

    _run.__doc__ = f"Segment one {spec.modality} scan with TotalSegmentator ``{spec.task_name}``."
    _load.__doc__ = f"Load TotalSegmentator ``{spec.task_name}`` once for sequential scans."
    return _run, _load


run_liver_segments, load_liver_segments = _make_runner(LIVER_SEGMENTS_SPEC)
run_liver_segments_mr, load_liver_segments_mr = _make_runner(LIVER_SEGMENTS_MR_SPEC)
run_liver_lesions, load_liver_lesions = _make_runner(LIVER_LESIONS_SPEC)
run_liver_lesions_mr, load_liver_lesions_mr = _make_runner(LIVER_LESIONS_MR_SPEC)
run_cerebral_bleed, load_cerebral_bleed = _make_runner(CEREBRAL_BLEED_SPEC)
run_pleural_effusion, load_pleural_effusion = _make_runner(PLEURAL_EFFUSION_SPEC)
run_vertebrae_mr, load_vertebrae_mr = _make_runner(VERTEBRAE_MR_SPEC)
run_kidney_cysts, load_kidney_cysts = _make_runner(KIDNEY_CYSTS_SPEC)
run_trunk_cavities, load_trunk_cavities = _make_runner(TRUNK_CAVITIES_SPEC)

LIVER_SEGMENTS_MODEL = _declaration(
    LIVER_SEGMENTS_SPEC, run_symbol="run_liver_segments", cohort_symbol="load_liver_segments"
)
LIVER_SEGMENTS_MR_MODEL = _declaration(
    LIVER_SEGMENTS_MR_SPEC,
    run_symbol="run_liver_segments_mr",
    cohort_symbol="load_liver_segments_mr",
)
LIVER_LESIONS_MODEL = _declaration(
    LIVER_LESIONS_SPEC, run_symbol="run_liver_lesions", cohort_symbol="load_liver_lesions"
)
LIVER_LESIONS_MR_MODEL = _declaration(
    LIVER_LESIONS_MR_SPEC, run_symbol="run_liver_lesions_mr", cohort_symbol="load_liver_lesions_mr"
)
CEREBRAL_BLEED_MODEL = _declaration(
    CEREBRAL_BLEED_SPEC, run_symbol="run_cerebral_bleed", cohort_symbol="load_cerebral_bleed"
)
PLEURAL_EFFUSION_MODEL = _declaration(
    PLEURAL_EFFUSION_SPEC, run_symbol="run_pleural_effusion", cohort_symbol="load_pleural_effusion"
)
VERTEBRAE_MR_MODEL = _declaration(
    VERTEBRAE_MR_SPEC, run_symbol="run_vertebrae_mr", cohort_symbol="load_vertebrae_mr"
)
KIDNEY_CYSTS_MODEL = _declaration(
    KIDNEY_CYSTS_SPEC, run_symbol="run_kidney_cysts", cohort_symbol="load_kidney_cysts"
)
TRUNK_CAVITIES_MODEL = _declaration(
    TRUNK_CAVITIES_SPEC, run_symbol="run_trunk_cavities", cohort_symbol="load_trunk_cavities"
)
