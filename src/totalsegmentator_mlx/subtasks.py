"""Apache-2.0 TotalSegmentator v2 MR and CT subtasks for MedMLX.

Importing this module does not import MLX or the nnunet-mlx engine.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal, TypedDict

import nibabel as nib
import numpy as np
from medmlx_core.declarations import EstimateImage, ImageInput, ModelDeclaration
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
from totalsegmentator_mlx.localization import ROI_MARGIN_MM, clean_body, localization_mask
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
from totalsegmentator_mlx.resampling import linear_zoom

if TYPE_CHECKING:
    from nnunet_mlx import ModelFolderPredictor

SUBTASK_SOURCE_PROFILE = "nnunet-v2.8.1-default"
_SUBTASK_LOCK = RLock()
type ChannelName = Literal["CT", "MR", "CBCT"]
type BodyMode = Literal["standard", "fast"]
_BODY_MODES: tuple[BodyMode, ...] = ("standard", "fast")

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
BODY_PART_LABELS: dict[int, str] = {
    1: "body_trunc",
    2: "body_extremities",
}
LUNG_VESSEL_LABELS: dict[int, str] = {
    1: "lung_airways",
    2: "lung_airways_wall",
    3: "lung_arteries",
    4: "lung_veins",
}
LUNG_NODULE_LABELS: dict[int, str] = {
    1: "lung",
    2: "lung_nodules",
}
HEAD_GLANDS_CAVITIES_LABELS: dict[int, str] = {
    1: "eye_left",
    2: "eye_right",
    3: "eye_lens_left",
    4: "eye_lens_right",
    5: "optic_nerve_left",
    6: "optic_nerve_right",
    7: "parotid_gland_left",
    8: "parotid_gland_right",
    9: "submandibular_gland_right",
    10: "submandibular_gland_left",
    11: "nasopharynx",
    12: "oropharynx",
    13: "hypopharynx",
    14: "nasal_cavity_right",
    15: "nasal_cavity_left",
    16: "auditory_canal_right",
    17: "auditory_canal_left",
    18: "soft_palate",
    19: "hard_palate",
}
HEAD_MUSCLES_LABELS: dict[int, str] = {
    1: "masseter_right",
    2: "masseter_left",
    3: "temporalis_right",
    4: "temporalis_left",
    5: "lateral_pterygoid_right",
    6: "lateral_pterygoid_left",
    7: "medial_pterygoid_right",
    8: "medial_pterygoid_left",
    9: "tongue",
    10: "digastric_right",
    11: "digastric_left",
}
HEADNECK_BONES_VESSELS_LABELS: dict[int, str] = {
    1: "larynx_air",
    2: "thyroid_cartilage",
    3: "hyoid",
    4: "cricoid_cartilage",
    5: "zygomatic_arch_right",
    6: "zygomatic_arch_left",
    7: "styloid_process_right",
    8: "styloid_process_left",
    9: "internal_carotid_artery_right",
    10: "internal_carotid_artery_left",
    11: "internal_jugular_vein_right",
    12: "internal_jugular_vein_left",
}
HEADNECK_MUSCLES_LABELS: dict[int, str] = {
    1: "sternocleidomastoid_right",
    2: "sternocleidomastoid_left",
    3: "superior_pharyngeal_constrictor",
    4: "middle_pharyngeal_constrictor",
    5: "inferior_pharyngeal_constrictor",
    6: "trapezius_right",
    7: "trapezius_left",
    8: "platysma_right",
    9: "platysma_left",
    10: "levator_scapulae_right",
    11: "levator_scapulae_left",
    12: "anterior_scalene_right",
    13: "anterior_scalene_left",
    14: "middle_scalene_right",
    15: "middle_scalene_left",
    16: "posterior_scalene_right",
    17: "posterior_scalene_left",
    18: "sterno_thyroid_right",
    19: "sterno_thyroid_left",
    20: "thyrohyoid_right",
    21: "thyrohyoid_left",
    22: "prevertebral_right",
    23: "prevertebral_left",
}
_HEADNECK_MUSCLES_PART_LABELS: dict[int, dict[int, str]] = {
    778: {i: HEADNECK_MUSCLES_LABELS[i] for i in range(1, 12)},
    779: {i - 11: HEADNECK_MUSCLES_LABELS[i] for i in range(12, 24)},
}
OCULOMOTOR_MUSCLES_LABELS: dict[int, str] = {
    1: "skull",
    2: "eyeball_right",
    3: "lateral_rectus_muscle_right",
    4: "superior_oblique_muscle_right",
    5: "levator_palpebrae_superioris_right",
    6: "superior_rectus_muscle_right",
    7: "medial_rectus_muscle_left",
    8: "inferior_oblique_muscle_right",
    9: "inferior_rectus_muscle_right",
    10: "optic_nerve_left",
    11: "eyeball_left",
    12: "lateral_rectus_muscle_left",
    13: "superior_oblique_muscle_left",
    14: "levator_palpebrae_superioris_left",
    15: "superior_rectus_muscle_left",
    16: "medial_rectus_muscle_right",
    17: "inferior_oblique_muscle_left",
    18: "inferior_rectus_muscle_left",
    19: "optic_nerve_right",
}
CRANIOFACIAL_STRUCTURES_LABELS: dict[int, str] = {
    1: "mandible",
    2: "teeth_lower",
    3: "skull",
    4: "head",
    5: "sinus_maxillary",
    6: "sinus_frontal",
    7: "teeth_upper",
}
ABDOMINAL_MUSCLES_LABELS: dict[int, str] = {
    1: "pectoralis_major_right",
    2: "pectoralis_major_left",
    3: "rectus_abdominis_right",
    4: "rectus_abdominis_left",
    5: "serratus_anterior_right",
    6: "serratus_anterior_left",
    7: "latissimus_dorsi_right",
    8: "latissimus_dorsi_left",
    9: "trapezius_right",
    10: "trapezius_left",
    11: "external_oblique_right",
    12: "external_oblique_left",
    13: "internal_oblique_right",
    14: "internal_oblique_left",
    15: "erector_spinae_right",
    16: "erector_spinae_left",
    17: "transversospinalis_right",
    18: "transversospinalis_left",
    19: "psoas_major_right",
    20: "psoas_major_left",
    21: "quadratus_lumborum_right",
    22: "quadratus_lumborum_left",
}
VENTRICLE_PARTS_LABELS: dict[int, str] = {
    1: "ventricle_frontal_horn_left",
    2: "ventricle_occipital_horn_left",
    3: "ventricle_body_left",
    4: "ventricle_temporal_horn_left",
    5: "ventricle_trigone_left",
    6: "ventricle_frontal_horn_right",
    7: "ventricle_occipital_horn_right",
    8: "ventricle_body_right",
    9: "ventricle_temporal_horn_right",
    10: "ventricle_trigone_right",
    11: "third_ventricle",
    12: "fourth_ventricle",
}
VERTEBRAE_BODY_LABELS: dict[int, str] = {
    1: "vertebrae_body",
    2: "intervertebral_discs",
}
TEETH_LABELS: dict[int, str] = {
    1: "lower_jawbone",
    2: "upper_jawbone",
    3: "left_inferior_alveolar_canal",
    4: "right_inferior_alveolar_canal",
    5: "left_maxillary_sinus",
    6: "right_maxillary_sinus",
    7: "pharynx",
    8: "bridge",
    9: "crown",
    10: "implant",
    11: "upper_right_central_incisor_fdi11",
    12: "upper_right_lateral_incisor_fdi12",
    13: "upper_right_canine_fdi13",
    14: "upper_right_first_premolar_fdi14",
    15: "upper_right_second_premolar_fdi15",
    16: "upper_right_first_molar_fdi16",
    17: "upper_right_second_molar_fdi17",
    18: "upper_right_third_molar_fdi18",
    19: "upper_left_central_incisor_fdi21",
    20: "upper_left_lateral_incisor_fdi22",
    21: "upper_left_canine_fdi23",
    22: "upper_left_first_premolar_fdi24",
    23: "upper_left_second_premolar_fdi25",
    24: "upper_left_first_molar_fdi26",
    25: "upper_left_second_molar_fdi27",
    26: "upper_left_third_molar_fdi28",
    27: "lower_left_central_incisor_fdi31",
    28: "lower_left_lateral_incisor_fdi32",
    29: "lower_left_canine_fdi33",
    30: "lower_left_first_premolar_fdi34",
    31: "lower_left_second_premolar_fdi35",
    32: "lower_left_first_molar_fdi36",
    33: "lower_left_second_molar_fdi37",
    34: "lower_left_third_molar_fdi38",
    35: "lower_right_central_incisor_fdi41",
    36: "lower_right_lateral_incisor_fdi42",
    37: "lower_right_canine_fdi43",
    38: "lower_right_first_premolar_fdi44",
    39: "lower_right_second_premolar_fdi45",
    40: "lower_right_first_molar_fdi46",
    41: "lower_right_second_molar_fdi47",
    42: "lower_right_third_molar_fdi48",
    43: "left_mandibular_incisive_canal_fdi103",
    44: "right_mandibular_incisive_canal_fdi104",
    45: "lingual_canal",
    46: "upper_right_central_incisor_pulp_fdi111",
    47: "upper_right_lateral_incisor_pulp_fdi112",
    48: "upper_right_canine_pulp_fdi113",
    49: "upper_right_first_premolar_pulp_fdi114",
    50: "upper_right_second_premolar_pulp_fdi115",
    51: "upper_right_first_molar_pulp_fdi116",
    52: "upper_right_second_molar_pulp_fdi117",
    53: "upper_right_third_molar_pulp_fdi118",
    54: "upper_left_central_incisor_pulp_fdi121",
    55: "upper_left_lateral_incisor_pulp_fdi122",
    56: "upper_left_canine_pulp_fdi123",
    57: "upper_left_first_premolar_pulp_fdi124",
    58: "upper_left_second_premolar_pulp_fdi125",
    59: "upper_left_first_molar_pulp_fdi126",
    60: "upper_left_second_molar_pulp_fdi127",
    61: "upper_left_third_molar_pulp_fdi128",
    62: "lower_left_central_incisor_pulp_fdi131",
    63: "lower_left_lateral_incisor_pulp_fdi132",
    64: "lower_left_canine_pulp_fdi133",
    65: "lower_left_first_premolar_pulp_fdi134",
    66: "lower_left_second_premolar_pulp_fdi135",
    67: "lower_left_first_molar_pulp_fdi136",
    68: "lower_left_second_molar_pulp_fdi137",
    69: "lower_left_third_molar_pulp_fdi138",
    70: "lower_right_central_incisor_pulp_fdi141",
    71: "lower_right_lateral_incisor_pulp_fdi142",
    72: "lower_right_canine_pulp_fdi143",
    73: "lower_right_first_premolar_pulp_fdi144",
    74: "lower_right_second_premolar_pulp_fdi145",
    75: "lower_right_first_molar_pulp_fdi146",
    76: "lower_right_second_molar_pulp_fdi147",
    77: "lower_right_third_molar_pulp_fdi148",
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
    channel_name: ChannelName
    example: str
    task_ids: tuple[int, ...]
    configuration: str
    spacing_xyz: tuple[float, float, float] | None
    step_fraction: float
    labels: Mapping[int, str]
    dataset_labels: Mapping[int, Mapping[str, int]]
    peak_memory_gb: float
    crop_task_id: int | None = None
    crop_channel_name: ChannelName | None = None
    crop_spacing: float = 6.0
    crop_roi_ids: frozenset[int] = frozenset()
    # Upstream crops with a 20 mm margin around the default rough model's ROI; a dedicated
    # crop model (``crop_spec``) keeps the task's own margin.
    crop_margin_mm: float = ROI_MARGIN_MM
    crop_spec: SubtaskSpec | None = None
    label_remaps: Mapping[int, Mapping[int, int]] | None = None
    default_precision: Precision = PRECISION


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
    estimator = (
        "estimate_body_peak_bytes"
        if spec.model_id in {"totalsegmentator-body", "totalsegmentator-vertebrae-body"}
        else "estimate_subtask_peak_bytes"
    )
    return {
        "id": spec.model_id,
        "label": spec.label,
        "task": "segmentation",
        "run": f"{__name__}:{run_symbol}",
        "cohort": f"{__name__}:{cohort_symbol}",
        "input_requirements": [{"images": {"image_path": _image_requirement(spec.modality)}}],
        "validate_arguments": f"{__name__}:validate_arguments",
        "estimate_peak_bytes": f"{__name__}:{estimator}",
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
        staged = linear_zoom(data, factors, truncate=False).astype(np.float32)
    else:
        staged = linear_zoom(data, factors, truncate=True)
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
    channel_name: ChannelName,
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
        profile = SOURCE_PROFILE if task_id in (297, 298, 300) else SUBTASK_SOURCE_PROFILE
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


_CT_BODY_TASKS = ((299,), (300,))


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
    if task_ids in _CT_BODY_TASKS:
        # Upstream cleans the CT body task's components on the model grid before restoration.
        zooms = nib.Nifti1Image(combined, prepared.affine).header.get_zooms()
        combined = clean_body(combined, zooms)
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


def _validate_spec_folders(spec: SubtaskSpec, root: Path) -> None:
    if spec.crop_spec is not None:
        _validate_spec_folders(spec.crop_spec, root)
    elif spec.crop_task_id is not None:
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


def _predict_spec_image(
    spec: SubtaskSpec,
    source: nib.Nifti1Image,
    root: Path,
    networks: _SubtaskNetworks,
) -> nib.Nifti1Image:
    preserve_float = _preserve_float_mri(source, spec.modality)
    if spec.crop_spec is None and spec.crop_task_id is None:
        return _segment_single_grid(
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
    if spec.crop_spec is not None:
        rough = _predict_spec_image(spec.crop_spec, source, root, networks)
    else:
        assert spec.crop_task_id is not None
        # Upstream tiles the total and total_mr models with step 0.8 and every other task,
        # including the body crop model, with 0.5.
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
        return nib.Nifti1Image(np.zeros(source.shape, dtype=np.uint8), source.affine)
    cropped, box = _crop_volume(source, mask, spec.crop_margin_mm, preserve_float=preserve_float)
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
    return source_labels(full, source)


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
    _validate_spec_folders(spec, root)
    result = _predict_spec_image(spec, source, root, networks)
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


def validate_arguments(*, precision: Precision, overwrite: object, **_: object) -> None:
    """Check the shared subtask options without opening a scan or checkpoint."""
    check_precision(precision)
    if type(overwrite) is not bool:
        raise InvalidInputError("overwrite must be boolean")


def estimate_subtask_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object], reference_peak_bytes: int | None = None,
) -> int | None:
    """Reserve native-grid image and restoration buffers above each task's measured peak.

    The crop is unknown before segmentation. The measured peak covers the network
    working set and this allowance uses the whole field of view.
    """
    if not reference_peak_bytes or len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape = images[0]["shape"]
    if len(shape) != 3 or min(shape) <= 0:
        return None
    return reference_peak_bytes + 8 * math.prod(shape)


def estimate_body_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object], reference_peak_bytes: int | None = None,
) -> int | None:
    """Allow for CT body and vertebral tiles beyond the reference scan."""
    # Across three full CTs the highest peak less native buffers was 2.54 GB
    # (rounded up). Keep headroom for tile placement and higher future references.
    base = estimate_subtask_peak_bytes(
        arguments=arguments, images=images, device=device,
        reference_peak_bytes=max(reference_peak_bytes or 0, 2_650_000_000),
    )
    if base is None:
        return None
    spacing = images[0]["spacing_mm"]
    if not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(images[0]["shape"], spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    # A thick-slice scan can have fewer native voxels but a larger network grid.
    # Allow for the float32 resampled CT on that grid before any cropping.
    mm = 6.0 if arguments.get("mode") == "fast" else 1.5
    return base + 4 * math.prod(math.ceil(x / mm) for x in extent)


def estimate_mr_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Allow for full-grid MRI resampling and label restoration before any crop."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    mm = {"fast": 3.0, "coarse": 6.0}.get(str(arguments.get("mode")), 1.5)
    voxels = math.prod(math.ceil(n / mm) for n in extent)
    return 2_460_000_000 + 4 * math.prod(shape) + 8 * voxels


def validate_mr_arguments(
    *, mode: Mode, classes: Sequence[str] | None, roi_subset: Sequence[str] | None,
    precision: Precision, **_: object,
) -> None:
    """Verify MRI label selection and resolution before inference."""
    check_precision(precision)
    _mr_options(mode, classes, roi_subset)


def _mr_options(
    mode: Mode, classes: Sequence[str] | None, roi_subset: Sequence[str] | None,
) -> tuple[dict[int, str] | None, dict[int, str], tuple[int, ...]]:
    if roi_subset is not None and classes is not None:
        raise InvalidInputError("roi_subset cannot be combined with classes")
    roi = None if roi_subset is None else _select_mr_labels(roi_subset)
    selected = roi if roi is not None else _select_mr_labels(classes)
    task_ids = _mr_task_ids(mode, roi)
    return roi, selected, task_ids


def _run_mr_with_networks(
    source: nib.Nifti1Image,
    targets: dict[str, Path],
    root: Path,
    revision: str | None,
    networks: _SubtaskNetworks,
    *,
    mode: Mode,
    roi: dict[int, str] | None,
    selected: dict[int, str],
    task_ids: tuple[int, ...],
    filter_labels: bool,
    precision: Precision,
) -> SubtaskRunResult:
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

    if filter_labels:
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
        roi, selected, task_ids = _mr_options(mode, classes, roi_subset)
        source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
        return _run_mr_with_networks(
            source,
            targets,
            self._folder,
            self._revision,
            networks,
            mode=mode,
            roi=roi,
            selected=selected,
            task_ids=task_ids,
            filter_labels=roi is not None or classes is not None,
            precision=self._precision,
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
    roi, selected, task_ids = _mr_options(mode, classes, roi_subset)
    source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
    if weights_path is None:
        import_mlx()
    folder = cached_model_folder("totalsegmentator-mr", weights_path)
    networks = _SubtaskNetworks(retain=False, precision=precision)
    try:
        return _run_mr_with_networks(
            source,
            targets,
            folder,
            weights_revision(folder),
            networks,
            mode=mode,
            roi=roi,
            selected=selected,
            task_ids=task_ids,
            filter_labels=roi is not None or classes is not None,
            precision=precision,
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
    "validate_arguments": f"{__name__}:validate_mr_arguments",
    "estimate_peak_bytes": "totalsegmentator_mlx.subtasks:estimate_mr_peak_bytes",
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
    peak_memory_gb=2.68,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({5}),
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
    peak_memory_gb=2.72,
    crop_task_id=297,
    crop_channel_name="CT",
    crop_spacing=3.0,
    crop_roi_ids=frozenset({5}),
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
    peak_memory_gb=2.56,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({1, 2, 3, 5, 20}),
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
LUNG_VESSELS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-lung-vessels",
    task_name="lung_vessels",
    label="TotalSegmentator lung vessels and airways (CT)",
    summary="Pulmonary airways, airway walls, arteries and veins on chest CT.",
    modality="CT",
    channel_name="CT",
    example="chest_ct.nii.gz",
    task_ids=(117,),
    configuration="3d_fullres",
    spacing_xyz=(0.703125, 0.703125, 1.0),
    step_fraction=0.5,
    labels=LUNG_VESSEL_LABELS,
    dataset_labels={117: _expected_labels_from_map(LUNG_VESSEL_LABELS)},
    peak_memory_gb=2.77,
    crop_task_id=297,
    crop_channel_name="CT",
    crop_spacing=3.0,
    crop_roi_ids=frozenset({10, 11, 12, 13, 14}),
)
LUNG_NODULES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-lung-nodules",
    task_name="lung_nodules",
    label="TotalSegmentator lung nodules (CT)",
    summary="Lungs and pulmonary nodules on chest CT with automatic lung cropping.",
    modality="CT",
    channel_name="CT",
    example="chest_ct.nii.gz",
    task_ids=(913,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels=LUNG_NODULE_LABELS,
    dataset_labels={913: {"background": 0, "lung": 1, "lung_nodule": 2}},
    peak_memory_gb=3.32,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({10, 11, 12, 13, 14}),
    default_precision="fast-fp32",
)
HEAD_GLANDS_CAVITIES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-head-glands-cavities",
    task_name="head_glands_cavities",
    label="TotalSegmentator head glands and cavities (CT)",
    summary="19 head glands, eyes, lenses, optic nerves, pharynx and palate structures on CT.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(775,),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels=HEAD_GLANDS_CAVITIES_LABELS,
    dataset_labels={775: _expected_labels_from_map(HEAD_GLANDS_CAVITIES_LABELS)},
    peak_memory_gb=2.49,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({91}),
)
HEAD_MUSCLES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-head-muscles",
    task_name="head_muscles",
    label="TotalSegmentator head muscles (CT)",
    summary="11 masticatory muscles, tongue and digastric muscles on head CT.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(777,),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels=HEAD_MUSCLES_LABELS,
    dataset_labels={777: _expected_labels_from_map(HEAD_MUSCLES_LABELS)},
    peak_memory_gb=2.80,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({91}),
)
HEADNECK_BONES_VESSELS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-headneck-bones-vessels",
    task_name="headneck_bones_vessels",
    label="TotalSegmentator head and neck bones and vessels (CT)",
    summary="12 laryngeal cartilages, hyoid, carotid arteries and jugular veins on head/neck CT.",
    modality="CT",
    channel_name="CT",
    example="head_neck_ct.nii.gz",
    task_ids=(776,),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels=HEADNECK_BONES_VESSELS_LABELS,
    dataset_labels={776: _expected_labels_from_map(HEADNECK_BONES_VESSELS_LABELS)},
    peak_memory_gb=2.96,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({40, 43, 46, 50, 73, 74}),
)
HEADNECK_MUSCLES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-headneck-muscles",
    task_name="headneck_muscles",
    label="TotalSegmentator head and neck muscles (CT)",
    summary="23 neck, scalene, pharyngeal constrictor and prevertebral muscles on CT.",
    modality="CT",
    channel_name="CT",
    example="head_neck_ct.nii.gz",
    task_ids=(778, 779),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels=HEADNECK_MUSCLES_LABELS,
    dataset_labels={
        778: _expected_labels_from_map(_HEADNECK_MUSCLES_PART_LABELS[778]),
        779: _expected_labels_from_map(_HEADNECK_MUSCLES_PART_LABELS[779]),
    },
    peak_memory_gb=2.96,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({40, 43, 46, 50, 73, 74}),
    label_remaps={
        778: {i: i for i in range(1, 12)},
        779: {i: i + 11 for i in range(1, 13)},
    },
)
OCULOMOTOR_MUSCLES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-oculomotor-muscles",
    task_name="oculomotor_muscles",
    label="TotalSegmentator oculomotor muscles (CT)",
    summary="19 orbital extraocular muscles, eyeballs, optic nerves and skull on head CT.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(351,),
    configuration="3d_fullres",
    spacing_xyz=(0.47251562774181366, 0.47251562774181366, 0.8500002026557922),
    step_fraction=0.5,
    labels=OCULOMOTOR_MUSCLES_LABELS,
    dataset_labels={351: _expected_labels_from_map(OCULOMOTOR_MUSCLES_LABELS)},
    peak_memory_gb=2.93,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({91}),
)
CRANIOFACIAL_STRUCTURES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-craniofacial-structures",
    task_name="craniofacial_structures",
    label="TotalSegmentator craniofacial structures (CT)",
    summary="Mandible, skull, maxillary and frontal sinuses and dental arches on CT.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(115,),
    configuration="3d_fullres",
    spacing_xyz=(0.5, 0.5, 0.5),
    step_fraction=0.5,
    labels=CRANIOFACIAL_STRUCTURES_LABELS,
    dataset_labels={115: _expected_labels_from_map(CRANIOFACIAL_STRUCTURES_LABELS)},
    peak_memory_gb=2.94,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({91}),
)
ABDOMINAL_MUSCLES_SPEC = SubtaskSpec(
    model_id="totalsegmentator-abdominal-muscles",
    task_name="abdominal_muscles",
    label="TotalSegmentator abdominal muscles (CT)",
    summary="22 abdominal, paraspinal and thoracic wall muscles on trunk CT.",
    modality="CT",
    channel_name="CT",
    example="abdomen_ct.nii.gz",
    task_ids=(952,),
    configuration="3d_fullres_high",
    spacing_xyz=(0.75, 0.75, 1.0),
    step_fraction=0.5,
    labels=ABDOMINAL_MUSCLES_LABELS,
    dataset_labels={952: _expected_labels_from_map(ABDOMINAL_MUSCLES_LABELS)},
    peak_memory_gb=3.08,
    crop_task_id=300,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({1}),
)
VENTRICLE_PARTS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-ventricle-parts",
    task_name="ventricle_parts",
    label="TotalSegmentator cerebral ventricle parts (CT)",
    summary="12 lateral, third and fourth cerebral ventricle subparts on head CT.",
    modality="CT",
    channel_name="CT",
    example="head_ct.nii.gz",
    task_ids=(552,),
    configuration="3d_fullres",
    spacing_xyz=(0.4384765625, 0.4345703125, 1.0),
    step_fraction=0.5,
    labels=VENTRICLE_PARTS_LABELS,
    dataset_labels={552: _expected_labels_from_map(VENTRICLE_PARTS_LABELS)},
    peak_memory_gb=3.31,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({90}),
)
HIP_IMPLANT_SPEC = SubtaskSpec(
    model_id="totalsegmentator-hip-implant",
    task_name="hip_implant",
    label="TotalSegmentator hip implant (CT)",
    summary="Hip implant segmentation on pelvic or trunk CT with automatic femur/hip cropping.",
    modality="CT",
    channel_name="CT",
    example="pelvis_ct.nii.gz",
    task_ids=(260,),
    configuration="3d_fullres",
    spacing_xyz=None,
    step_fraction=0.5,
    labels={1: "hip_implant"},
    dataset_labels={260: {"background": 0, "implant": 1}},
    peak_memory_gb=3.28,
    crop_task_id=298,
    crop_channel_name="CT",
    crop_spacing=6.0,
    crop_roi_ids=frozenset({75, 76, 77, 78}),
)
BREASTS_SPEC = SubtaskSpec(
    model_id="totalsegmentator-breasts",
    task_name="breasts",
    label="TotalSegmentator breasts (CT)",
    summary="Breast tissue segmentation on chest or whole-body CT.",
    modality="CT",
    channel_name="CT",
    example="chest_ct.nii.gz",
    task_ids=(527,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels={1: "breast"},
    dataset_labels={527: {"background": 0, "breast": 1}},
    peak_memory_gb=2.31,
)
VERTEBRAE_BODY_SPEC = SubtaskSpec(
    model_id="totalsegmentator-vertebrae-body",
    task_name="vertebrae_body",
    label="TotalSegmentator vertebral bodies and discs (CT)",
    summary="Vertebral bodies and intervertebral discs on spine or trunk CT.",
    modality="CT",
    channel_name="CT",
    example="spine_ct.nii.gz",
    task_ids=(305,),
    configuration="3d_fullres",
    spacing_xyz=(1.5, 1.5, 1.5),
    step_fraction=0.5,
    labels=VERTEBRAE_BODY_LABELS,
    dataset_labels={305: _expected_labels_from_map(VERTEBRAE_BODY_LABELS)},
    peak_memory_gb=2.32,
)
TEETH_SPEC = SubtaskSpec(
    model_id="totalsegmentator-teeth",
    task_name="teeth",
    label="TotalSegmentator teeth and jaw (CT/CBCT)",
    summary="77 maxillofacial, individual FDI tooth and dental pulp structures on CT or CBCT.",
    modality="CT",
    channel_name="CBCT",
    example="head_ct.nii.gz",
    task_ids=(113,),
    configuration="3d_lowres_high",
    spacing_xyz=(0.5, 0.5, 0.5),
    step_fraction=0.5,
    labels=TEETH_LABELS,
    dataset_labels={113: _expected_labels_from_map(TEETH_LABELS)},
    peak_memory_gb=2.79,
    crop_spec=CRANIOFACIAL_STRUCTURES_SPEC,
    crop_roi_ids=frozenset({2, 7}),
    crop_margin_mm=10.0,
)


def _body_spec_for_mode(modality: Literal["CT", "MRI"], mode: BodyMode) -> SubtaskSpec:
    if mode not in _BODY_MODES:
        raise InvalidInputError(f"mode must be one of {', '.join(_BODY_MODES)}")
    if modality == "CT":
        tid = 299 if mode == "standard" else 300
        spacing = (1.5, 1.5, 1.5) if mode == "standard" else (6.0, 6.0, 6.0)
        return SubtaskSpec(
            model_id="totalsegmentator-body",
            task_name="body",
            label="TotalSegmentator body (CT)",
            summary="Body trunk and extremities on CT (standard 1.5 mm or fast 6 mm).",
            modality="CT",
            channel_name="CT",
            example="ct.nii.gz",
            task_ids=(tid,),
            configuration="3d_fullres",
            spacing_xyz=spacing,
            step_fraction=0.5,
            labels=BODY_PART_LABELS,
            dataset_labels={tid: _expected_labels_from_map(BODY_PART_LABELS)},
            peak_memory_gb=2.32,
        )
    tid = 597 if mode == "standard" else 598
    spacing = (1.5, 1.5, 1.5) if mode == "standard" else (6.0, 6.0, 6.0)
    return SubtaskSpec(
        model_id="totalsegmentator-body-mr",
        task_name="body_mr",
        label="TotalSegmentator body (MRI)",
        summary="Body trunk and extremities on MRI (standard 1.5 mm or fast 6 mm).",
        modality="MRI",
        channel_name="MR",
        example="mri.nii.gz",
        task_ids=(tid,),
        configuration="3d_fullres",
        spacing_xyz=spacing,
        step_fraction=0.5,
        labels=BODY_PART_LABELS,
        dataset_labels={tid: _expected_labels_from_map(BODY_PART_LABELS)},
        peak_memory_gb=3.18,
    )


class BodySubtaskModel:
    """Reusable TotalSegmentator body (CT or MRI) model supporting standard and fast modes."""

    def __init__(
        self,
        modality: Literal["CT", "MRI"],
        *,
        weights_path: PathLike | None = None,
        precision: Precision = PRECISION,
    ) -> None:
        check_precision(precision)
        self._modality: Literal["CT", "MRI"] = modality
        self._precision: Precision = precision
        self._model_id = "totalsegmentator-body" if modality == "CT" else "totalsegmentator-body-mr"
        if weights_path is None:
            import_mlx()
        self._folder = cached_model_folder(self._model_id, weights_path)
        self._revision = weights_revision(self._folder)
        self._networks: _SubtaskNetworks | None = _SubtaskNetworks(retain=True, precision=precision)

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        mode: BodyMode = "standard",
        overwrite: bool = False,
    ) -> SubtaskRunResult:
        """Segment body trunk and extremities in ``standard`` (1.5 mm) or ``fast`` (6 mm) mode."""
        networks = self._networks
        if networks is None:
            raise RuntimeError(f"{self._model_id} model is closed")
        spec = _body_spec_for_mode(self._modality, mode)
        source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
        _validate_spec_folders(spec, self._folder)
        result = _predict_spec_image(spec, source, self._folder, networks)
        return _publish_subtask(
            result,
            targets,
            spec.labels,
            spec.labels,
            task_name=spec.task_name,
            mode=mode,
            revision=self._revision,
            precision=self._precision,
        )

    def close(self) -> None:
        """Release retained networks and MLX cache."""
        if self._networks is not None:
            self._networks.close()
            self._networks = None

    def __enter__(self) -> BodySubtaskModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _run_body_modality(
    modality: Literal["CT", "MRI"],
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    mode: BodyMode = "standard",
    overwrite: bool = False,
    precision: Precision = PRECISION,
) -> SubtaskRunResult:
    check_precision(precision)
    spec = _body_spec_for_mode(modality, mode)
    source, targets = _check_input_and_targets(image_path, output_dir, overwrite=overwrite)
    if weights_path is None:
        import_mlx()
    folder = cached_model_folder(spec.model_id, weights_path)
    networks = _SubtaskNetworks(retain=False, precision=precision)
    try:
        _validate_spec_folders(spec, folder)
        result = _predict_spec_image(spec, source, folder, networks)
        return _publish_subtask(
            result,
            targets,
            spec.labels,
            spec.labels,
            task_name=spec.task_name,
            mode=mode,
            revision=weights_revision(folder),
            precision=precision,
        )
    finally:
        networks.close()


def run_body(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    mode: BodyMode = "standard",
    overwrite: bool = False,
    precision: Precision = PRECISION,
) -> SubtaskRunResult:
    """Segment body trunk and extremities in CT with TotalSegmentator ``body``."""
    return _run_body_modality(
        "CT",
        image_path=image_path,
        output_dir=output_dir,
        weights_path=weights_path,
        mode=mode,
        overwrite=overwrite,
        precision=precision,
    )


def load_body(
    *,
    weights_path: PathLike | None = None,
    precision: Precision = PRECISION,
) -> BodySubtaskModel:
    """Load TotalSegmentator ``body`` once for sequential CT scans."""
    return BodySubtaskModel("CT", weights_path=weights_path, precision=precision)


def run_body_mr(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    mode: BodyMode = "standard",
    overwrite: bool = False,
    precision: Precision = PRECISION,
) -> SubtaskRunResult:
    """Segment body trunk and extremities in MRI with TotalSegmentator ``body_mr``."""
    return _run_body_modality(
        "MRI",
        image_path=image_path,
        output_dir=output_dir,
        weights_path=weights_path,
        mode=mode,
        overwrite=overwrite,
        precision=precision,
    )


def load_body_mr(
    *,
    weights_path: PathLike | None = None,
    precision: Precision = PRECISION,
) -> BodySubtaskModel:
    """Load TotalSegmentator ``body_mr`` once for sequential MRI scans."""
    return BodySubtaskModel("MRI", weights_path=weights_path, precision=precision)


BODY_MODEL = _declaration(
    _body_spec_for_mode("CT", "standard"), run_symbol="run_body", cohort_symbol="load_body"
)
BODY_MR_MODEL = _declaration(
    _body_spec_for_mode("MRI", "standard"), run_symbol="run_body_mr", cohort_symbol="load_body_mr"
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
    default_prec = spec.default_precision

    def _run(
        *,
        image_path: PathLike,
        output_dir: PathLike,
        weights_path: PathLike | None = None,
        overwrite: bool = False,
        precision: Precision = default_prec,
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
        precision: Precision = default_prec,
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
run_lung_vessels, load_lung_vessels = _make_runner(LUNG_VESSELS_SPEC)
run_lung_nodules, load_lung_nodules = _make_runner(LUNG_NODULES_SPEC)
run_head_glands_cavities, load_head_glands_cavities = _make_runner(HEAD_GLANDS_CAVITIES_SPEC)
run_head_muscles, load_head_muscles = _make_runner(HEAD_MUSCLES_SPEC)
run_headneck_bones_vessels, load_headneck_bones_vessels = _make_runner(HEADNECK_BONES_VESSELS_SPEC)
run_headneck_muscles, load_headneck_muscles = _make_runner(HEADNECK_MUSCLES_SPEC)
run_oculomotor_muscles, load_oculomotor_muscles = _make_runner(OCULOMOTOR_MUSCLES_SPEC)
run_craniofacial_structures, load_craniofacial_structures = _make_runner(
    CRANIOFACIAL_STRUCTURES_SPEC
)
run_abdominal_muscles, load_abdominal_muscles = _make_runner(ABDOMINAL_MUSCLES_SPEC)
run_ventricle_parts, load_ventricle_parts = _make_runner(VENTRICLE_PARTS_SPEC)
run_hip_implant, load_hip_implant = _make_runner(HIP_IMPLANT_SPEC)
run_breasts, load_breasts = _make_runner(BREASTS_SPEC)
run_vertebrae_body, load_vertebrae_body = _make_runner(VERTEBRAE_BODY_SPEC)
run_teeth, load_teeth = _make_runner(TEETH_SPEC)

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
LUNG_VESSELS_MODEL = _declaration(
    LUNG_VESSELS_SPEC, run_symbol="run_lung_vessels", cohort_symbol="load_lung_vessels"
)
LUNG_NODULES_MODEL = _declaration(
    LUNG_NODULES_SPEC, run_symbol="run_lung_nodules", cohort_symbol="load_lung_nodules"
)
HEAD_GLANDS_CAVITIES_MODEL = _declaration(
    HEAD_GLANDS_CAVITIES_SPEC,
    run_symbol="run_head_glands_cavities",
    cohort_symbol="load_head_glands_cavities",
)
HEAD_MUSCLES_MODEL = _declaration(
    HEAD_MUSCLES_SPEC, run_symbol="run_head_muscles", cohort_symbol="load_head_muscles"
)
HEADNECK_BONES_VESSELS_MODEL = _declaration(
    HEADNECK_BONES_VESSELS_SPEC,
    run_symbol="run_headneck_bones_vessels",
    cohort_symbol="load_headneck_bones_vessels",
)
HEADNECK_MUSCLES_MODEL = _declaration(
    HEADNECK_MUSCLES_SPEC,
    run_symbol="run_headneck_muscles",
    cohort_symbol="load_headneck_muscles",
)
OCULOMOTOR_MUSCLES_MODEL = _declaration(
    OCULOMOTOR_MUSCLES_SPEC,
    run_symbol="run_oculomotor_muscles",
    cohort_symbol="load_oculomotor_muscles",
)
CRANIOFACIAL_STRUCTURES_MODEL = _declaration(
    CRANIOFACIAL_STRUCTURES_SPEC,
    run_symbol="run_craniofacial_structures",
    cohort_symbol="load_craniofacial_structures",
)
ABDOMINAL_MUSCLES_MODEL = _declaration(
    ABDOMINAL_MUSCLES_SPEC,
    run_symbol="run_abdominal_muscles",
    cohort_symbol="load_abdominal_muscles",
)
VENTRICLE_PARTS_MODEL = _declaration(
    VENTRICLE_PARTS_SPEC, run_symbol="run_ventricle_parts", cohort_symbol="load_ventricle_parts"
)
HIP_IMPLANT_MODEL = _declaration(
    HIP_IMPLANT_SPEC, run_symbol="run_hip_implant", cohort_symbol="load_hip_implant"
)
BREASTS_MODEL = _declaration(
    BREASTS_SPEC, run_symbol="run_breasts", cohort_symbol="load_breasts"
)
VERTEBRAE_BODY_MODEL = _declaration(
    VERTEBRAE_BODY_SPEC, run_symbol="run_vertebrae_body", cohort_symbol="load_vertebrae_body"
)
TEETH_MODEL = _declaration(
    TEETH_SPEC, run_symbol="run_teeth", cohort_symbol="load_teeth"
)
