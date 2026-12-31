"""Admit the released CT model identities before loading model weights."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import PathLike
from medmlx_core.weights import cached_weights, pinned_revision, weights_revision
from medmlx_core.weights import model_folder as weights_folder

from totalsegmentator_mlx.labels import (
    BODY_LABELS,
    BODY_MODEL,
    LABELS,
    MODEL_PARTS,
    PART_LABELS,
    QUALITY_MODELS,
)

# nnunet-mlx compatibility profile for the released TotalSegmentator v2 CT models, and the
# precision that runs MLX kernels in the pinned PyTorch CPU float32 operation order.
SOURCE_PROFILE = "totalsegmentator-v2-ct"
type Precision = Literal["source-fp32", "fast-fp32", "fast-fp16"]
PRECISIONS: tuple[Precision, ...] = ("source-fp32", "fast-fp32", "fast-fp16")
PRECISION: Precision = "source-fp32"
# The total CT task defaults to Metal/NAX FP32 convolutions: about 30% faster per tile
# than the source order on an M5 Max. Their masks differed from source-fp32 in 3 voxels
# on four CTs (docs/technical.md); precision="source-fp32" keeps upstream's order.
CT_PRECISION: Precision = "fast-fp32"

MODEL_ID = "totalsegmentator"
CHECKPOINT = "fold_0/checkpoint_final"
MODEL_FILES = (
    "plans.json", "dataset.json", f"{CHECKPOINT}/state.json", f"{CHECKPOINT}/weights.safetensors",
)

type Mode = Literal["standard", "fast", "coarse"]
MODES: tuple[Mode, ...] = ("standard", "fast", "coarse")
# Isotropic model grid in mm, as upstream resamples before each model.
TASK_SPACING: dict[int, float] = {
    **dict.fromkeys(PART_LABELS, 1.5),
    QUALITY_MODELS["fast"]: 3.0,
    QUALITY_MODELS["coarse"]: 6.0,
    BODY_MODEL: 6.0,
}


def model_labels(task_id: int) -> dict[int, str]:
    """Return a model's local label map; only the five parts need global remapping."""
    if task_id in PART_LABELS:
        return PART_LABELS[task_id]
    return BODY_LABELS if task_id == BODY_MODEL else LABELS


def select_parts(model_part: str | None) -> tuple[int, ...]:
    """Return the dataset IDs of the standard parts, in merge order, or just ``model_part``'s."""
    if model_part is None:
        return tuple(MODEL_PARTS.values())
    if model_part not in MODEL_PARTS:
        raise InvalidInputError(f"model_part must be one of {', '.join(MODEL_PARTS)}")
    return (MODEL_PARTS[model_part],)


def select_models(
    mode: str, model_part: str | None, roi_subset: Mapping[int, str] | None
) -> tuple[int, ...]:
    """Choose the dataset IDs to run for a mode, in merge order.

    ``standard`` gives the five 1.5 mm parts (291-295), or the one named ``model_part``;
    ``fast`` and ``coarse`` give the single 3 mm (297) or 6 mm (298) model. An ``roi_subset``
    (global ID to name) keeps only the standard parts that contain its labels.

    Raises:
        InvalidInputError: Unknown mode or part, or ``model_part`` with a non-standard mode.
    """
    if mode not in MODES:
        raise InvalidInputError(f"mode must be one of {', '.join(MODES)}")
    if mode != "standard":
        if model_part is not None:
            raise InvalidInputError("model_part requires mode='standard'")
        return (QUALITY_MODELS[mode],)
    parts = select_parts(model_part)
    if roi_subset is None:
        return parts
    names = set(roi_subset.values())
    return tuple(task for task in parts if names & set(PART_LABELS[task].values()))


def select_labels(prompt: list[str] | tuple[str, ...] | None) -> dict[int, str]:
    """Return global ID -> name for the canonical names in ``prompt`` (all 117 if ``None``).

    Raises ``InvalidInputError`` for an empty prompt or a name outside the released labels.
    """
    if prompt is None:
        return dict(LABELS)
    if not prompt or set(prompt) - set(LABELS.values()):
        raise InvalidInputError("Choose canonical TotalSegmentator organ names")
    return {number: name for number, name in LABELS.items() if name in prompt}


def run_weights(
    task_ids: tuple[int, ...], weights_path: PathLike | None,
) -> tuple[Path, str | None]:
    """Return the weights root and its Hub commit, downloading only the ``task_ids`` folders."""
    root = weights_folder(MODEL_ID, weights_path, folders=[str(task_id) for task_id in task_ids])
    # The managed root records a commit only once every folder is present, but each
    # folder it returns was downloaded at the pinned one.
    return root, pinned_revision(MODEL_ID) if weights_path is None else weights_revision(root)


def missing_files(task_ids: tuple[int, ...], weights_path: PathLike | None) -> tuple[str, ...]:
    """Name the ``task_ids`` files a run would download, or that ``weights_path`` lacks."""
    if weights_path is None:
        return tuple(
            f"{task_id}/{name}"
            for task_id in task_ids if cached_weights(MODEL_ID, folders=[str(task_id)]) is None
            for name in MODEL_FILES
        )
    root = Path(weights_path).expanduser()
    direct = root / "plans.json"
    dataset = None
    if direct.is_file():
        try:
            dataset = _dataset_id(read_object(direct))
        except (AssetNotReadyError, ValueError):
            return (direct.as_posix(),)
    missing: list[str] = []
    for task_id in task_ids:
        if dataset is not None and dataset != f"Dataset{task_id}":
            missing.extend((root / str(task_id) / name).as_posix() for name in MODEL_FILES)
            continue
        folder = model_folder(root, task_id)
        paths = [folder / name for name in MODEL_FILES]
        absent = [path for path in paths if not path.is_file() or not path.stat().st_size]
        if absent:
            missing.extend(path.as_posix() for path in absent)
            continue
        try:
            validate_models(root, (task_id,))
        except (AssetNotReadyError, ValueError):
            missing.extend(path.as_posix() for path in paths[:2])
    return tuple(missing)


def model_folder(root: Path, task_id: int) -> Path:
    """Return ``root`` itself if it holds ``plans.json``, else the ``<root>/<task_id>`` folder."""
    return root if (root / "plans.json").is_file() else root / str(task_id)


def read_object(path: Path) -> dict[str, object]:
    """Read a JSON object; reject a missing file or non-object with ``AssetNotReadyError``.

    Malformed JSON and filesystem read errors propagate from the underlying reader.
    """
    if not path.is_file():
        raise AssetNotReadyError(f"Required model metadata is missing: {path}")
    payload: object = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise AssetNotReadyError(f"Expected a JSON object: {path}")
    return cast(dict[str, object], payload)


def _dataset_id(plans: Mapping[str, object]) -> str:
    return str(plans.get("dataset_name", "")).partition("_")[0]


def validate_folder(
    root: Path, task_id: int, *, channel_name: str, expected_labels: Mapping[str, int] | None,
) -> None:
    """Check the dataset, its channel and the converted fold-0 files before loading.

    A crop localizer may omit the label check when only its channel is specified.
    """
    folder = model_folder(root, task_id)
    plans = read_object(folder / "plans.json")
    dataset = read_object(folder / "dataset.json")
    if (
        _dataset_id(plans) != f"Dataset{task_id}"
        or dataset.get("channel_names") != {"0": channel_name}
        or (expected_labels is not None and dataset.get("labels") != expected_labels)
    ):
        raise AssetNotReadyError(
            f"Model must match Dataset{task_id}, its {channel_name} channel and labels"
        )
    for name in MODEL_FILES[2:]:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise AssetNotReadyError(f"Missing or empty fold-0 checkpoint file: {path}")


def validate_models(root: Path, task_ids: tuple[int, ...]) -> None:
    """Check metadata and the converted fold-0 checkpoint for every model before any input is read.

    Raises:
        AssetNotReadyError: A model folder is missing or mismatched, or its checkpoint lacks
            ``state.json`` or ``weights.safetensors``.
    """
    for task_id in task_ids:
        labels = model_labels(task_id)
        expected = {"background": 0, **{name: label for label, name in labels.items()}}
        validate_folder(root, task_id, channel_name="CT", expected_labels=expected)
