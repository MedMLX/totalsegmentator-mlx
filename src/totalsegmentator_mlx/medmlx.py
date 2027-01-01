"""TotalSegmentator's public operation, its reusable model and the MedMLX declaration.

Importing this module does not import MLX or the nnunet-mlx engine.
"""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration, physical_extent_mm
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.outputs import Artifact, OutputLabel, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.precision_tiers import parse_precision
from medmlx_core.runtime import import_mlx
from medmlx_core.timing import measure_stage
from medmlx_core.weights import model_folder as weights_folder

from totalsegmentator_mlx.labels import LABELS
from totalsegmentator_mlx.models import (
    CT_PRECISION,
    MODEL_ID,
    PRECISIONS,
    SOURCE_PROFILE,
    Mode,
    Precision,
    missing_files,
    run_weights,
)

if TYPE_CHECKING:
    import nibabel as nib
    from nnunet_mlx import NiftiPrediction

    from totalsegmentator_mlx.engine import Networks
    from totalsegmentator_mlx.pipeline import Request

MODEL: ModelDeclaration = {
    "id": MODEL_ID,
    "label": "TotalSegmentator",
    "task": "segmentation",
    "run": "totalsegmentator_mlx.medmlx:run",
    "input_requirements": [{"images": {"image_path": {"modality": "CT", "units": "HU"}}}],
    "validate_arguments": "totalsegmentator_mlx.medmlx:validate_arguments",
    "missing_cached_files": "totalsegmentator_mlx.medmlx:missing_cached_files",
    "estimate_peak_bytes": "totalsegmentator_mlx.medmlx:estimate_peak_bytes",
    "cohort": "totalsegmentator_mlx.medmlx:load_model",
    # Measured MLX peak for standard mode on a 768x768x101 abdominal CT; larger inputs need more.
    "peak_memory_gb": 5.0,
    "summary": (
        "Whole-body CT segmentation of 117 abdominal, chest, skeletal and pelvic organs "
        "(standard, fast or coarse; optional ROI/body crop) on Metal."
    ),
    "labels": {str(number): name for number, name in LABELS.items()},
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "output_dir": "totalsegmentator_out",
    },
}

# A workflow can borrow both images until its next stage has consumed them.
# Plain runs never retain the arrays. Paths identify exactly which result was published.
_CAPTURE: ContextVar[dict[Path, nib.Nifti1Image] | None] = ContextVar("volumes", default=None)


@contextmanager
def capture_volumes() -> Generator[dict[Path, nib.Nifti1Image]]:
    """Share this call's decoded CT and source-grid labels with a worker-local consumer."""
    images: dict[Path, nib.Nifti1Image] = {}
    token = _CAPTURE.set(images)
    try:
        yield images
    finally:
        _CAPTURE.reset(token)


# Every role is reserved on each run, so a run never leaves another run's files beside its own.
OUTPUT_FILES = {
    "mask": "mask.nii.gz",
    "probabilities": "probabilities.npz",
    "probability_properties": "probabilities.pkl",
}

class Details(TypedDict):
    """Run record in ``RunResult["details"]``; ``labels`` lists every model label."""

    weights_revision: str | None
    backend: Literal["metal"]
    mode: Mode
    source_profile: str
    precision: Precision
    folds: list[int]
    labels: list[OutputLabel]


type RunResult = _RunResult[Details]


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Project full-field CT allocations for the selected TotalSegmentator grid."""
    if len(images) != 1 or arguments.get("weights_path") is not None:
        return None
    shape = images[0]["shape"]
    extent = physical_extent_mm(images[0])
    if extent is None:
        return None
    # Standard mode loads one part at a time. Use its measured peak as the
    # working set, then allow for CT resampling and label restoration. Probability
    # export retains class maps and has a different allocation profile.
    if arguments.get("probabilities"):
        return None
    mm = {"fast": 3.0, "coarse": 6.0}.get(str(arguments.get("mode")), 1.5)
    voxels = math.prod(math.ceil(n / mm) for n in extent)
    # Dataset 298 peaked below 0.45 GB for coarse liver masks on three CTs with
    # source-fp32. Inside this grid, fast-fp32 peaked at 0.98 GB on two CTs: its
    # Metal/NAX convolutions add about 0.53 GB of workspace. Retain the standard
    # allowance outside the measured grid, class selection and precisions.
    coarse_network = {"source-fp32": 650_000_000, "fast-fp32": 1_000_000_000}.get(
        str(arguments.get("precision", CT_PRECISION))
    )
    coarse_only = (
        coarse_network is not None
        and arguments.get("mode") == "coarse"
        and arguments.get("classes") in (["liver"], ("liver",))
        and voxels <= 530_485
        and max(extent) <= 505
        and not any(arguments.get(key) for key in (
            "model_part", "roi_subset", "robust_crop", "body_seg", "force_split",
        ))
    )
    network = coarse_network if coarse_only and coarse_network else 5_000_000_000
    return network + 4 * math.prod(shape) + 8 * voxels


def validate_arguments(
    *, mode: Mode, model_part: str | None, classes: Sequence[str] | None,
    roi_subset: Sequence[str] | None, robust_crop: bool, body_seg: bool, force_split: bool,
    probabilities: bool, precision: Precision, **_: object,
) -> None:
    """Check the same crop, task, label and probability constraints as inference."""
    from totalsegmentator_mlx.pipeline import plan_request

    parse_precision(precision, PRECISIONS)
    plan_request(
        mode=mode, model_part=model_part, classes=classes, roi_subset=roi_subset,
        robust_crop=robust_crop, body_seg=body_seg, force_split=force_split,
        probabilities=probabilities,
    )


def missing_cached_files(*, arguments: Mapping[str, object]) -> tuple[str, ...]:
    """Name the weight files a bound request needs that are not in place yet."""
    from totalsegmentator_mlx.pipeline import plan_request, required_models

    task_ids, crop_task, _, _ = plan_request(
        mode=cast(Mode, arguments.get("mode", "standard")),
        model_part=cast(str | None, arguments.get("model_part")),
        roi_subset=cast(Sequence[str] | None, arguments.get("roi_subset")),
        robust_crop=cast(bool, arguments.get("robust_crop", False)),
        body_seg=cast(bool, arguments.get("body_seg", False)),
    )
    weights_path = cast(PathLike | None, arguments.get("weights_path"))
    return missing_files(required_models(task_ids, crop_task), weights_path)


def run(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    classes: Sequence[str] | None = None,
    mode: Mode = "standard",
    model_part: str | None = None,
    roi_subset: Sequence[str] | None = None,
    robust_crop: bool = False,
    body_seg: bool = False,
    force_split: bool = False,
    probabilities: bool = False,
    overwrite: bool = False,
    precision: Precision = CT_PRECISION,
) -> RunResult:
    """Segment a CT and write ``mask.nii.gz`` with global labels on the input grid.

    The mask is uint8 with global TotalSegmentator v2 ``total`` label IDs 1-117
    (``details["labels"]`` lists them) and background 0, with the input's shape,
    affine and header plus the upstream label table. Each network is released after
    its part; use :func:`load_model` to keep them loaded across CTs.

    Args:
        image_path: Finite 3D NIfTI-1 or NIfTI-2 CT (``.nii`` or ``.nii.gz``) in
            Hounsfield units; meter and micron headers convert to millimeters, and
            unspecified units count as millimeters.
        output_dir: Folder for the outputs; created if missing.
        weights_path: Root of the native dataset folders as published; when omitted, the
            folders this run needs download from MedMLX/totalsegmentator-mlx. Folders
            ``291``-``295`` serve ``standard``, ``297`` ``fast`` and ``298`` ``coarse``;
            crops also need ``298`` (ROI), ``297`` (robust ROI) or ``300`` (body). Each
            holds ``plans.json``, ``dataset.json`` and ``fold_0/checkpoint_final/`` with
            ``state.json`` and ``weights.safetensors``. A single dataset folder serves a
            run that needs only it.
        classes: Canonical structure names to keep; other labels become background
            after inference. Cannot be combined with ``roi_subset``.
        mode: ``standard`` (five 1.5 mm parts), ``fast`` (3 mm, upstream ``--fast``) or
            ``coarse`` (6 mm, upstream ``--fastest``).
        model_part: One standard part (``organs``, ``vertebrae``, ``cardiac``,
            ``muscles``, ``ribs``); standard mode only.
        roi_subset: Canonical structure names to localize at 6 mm and crop to, plus
            20 mm; standard mode then runs only their parts. Excludes ``classes``,
            ``model_part`` and ``body_seg``.
        robust_crop: Locate ``roi_subset`` with the 3 mm model; requires ``roi_subset``.
        body_seg: Crop to the Dataset300 body mask plus 3 mm.
        force_split: Split into three overlapping z slabs even for smaller volumes.
        probabilities: Also write ``probabilities.npz`` (float32 local-label
            probabilities on the model reader's grid) and ``probabilities.pkl`` (its
            nnU-Net geometry and crop properties). Needs one model and no crop or
            ``force_split``.
        overwrite: Replace existing outputs; an output may never be the input or a
            model file.
        precision: ``fast-fp32`` (default) and ``fast-fp16`` use Metal/NAX
            convolutions; ``source-fp32`` follows the pinned PyTorch CPU float32
            operation order on Metal.

    Returns:
        ``{"outputs": {role: path}, "artifacts": {...}, "details": {...}}`` with roles
        ``mask`` and, with ``probabilities``, ``probabilities`` and
        ``probability_properties``. The mask artifact is a ``label_map`` on
        ``image_path``'s grid whose labels are the classes the run can write (all
        117, or the ``classes``, ``model_part`` or ``roi_subset`` structures).

    Raises:
        InvalidInputError: Invalid options, CT or output paths; checked before weights
            download.
        AssetNotReadyError: Weights are missing, incomplete or mismatched.
        ModelExecutionError: Metal is unavailable or a restored grid or label map is invalid.
    """
    from totalsegmentator_mlx.engine import Networks
    from totalsegmentator_mlx.pipeline import required_models

    parse_precision(precision, PRECISIONS)
    request, targets = _case(
        image_path, output_dir, classes=classes, mode=mode, model_part=model_part,
        roi_subset=roi_subset, robust_crop=robust_crop, body_seg=body_seg,
        force_split=force_split, probabilities=probabilities, overwrite=overwrite,
    )
    if weights_path is None:
        import_mlx()
    models = required_models(request.task_ids, request.crop_task)
    folder, revision = run_weights(models, weights_path)
    networks = Networks(retain=False, precision=precision)
    try:
        return _segment(request, targets, folder, revision, networks, precision=precision)
    finally:
        networks.close()


class TotalSegmentatorModel:
    """TotalSegmentator with its weights source fixed and networks kept loaded until closed.

    Each network downloads and loads on first use and stays resident, so later CTs skip both;
    standard mode with crops keeps up to eight networks. :meth:`run` has the
    :func:`run` contract without ``weights_path``. CTs run one at a time.
    """

    def __init__(
        self,
        *,
        weights_path: PathLike | None = None,
        precision: Precision = CT_PRECISION,
    ) -> None:
        """Check ``weights_path``; omitted weights download when a CT first needs them."""
        from totalsegmentator_mlx.engine import Networks

        parse_precision(precision, PRECISIONS)
        self._precision: Precision = precision
        if weights_path is None:
            import_mlx()
        else:
            weights_folder(MODEL_ID, weights_path)
        self._weights_path = weights_path
        self._weights: dict[tuple[int, ...], tuple[Path, str | None]] = {}
        self._networks: Networks | None = Networks(retain=True, precision=precision)

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        classes: Sequence[str] | None = None,
        mode: Mode = "standard",
        model_part: str | None = None,
        roi_subset: Sequence[str] | None = None,
        robust_crop: bool = False,
        body_seg: bool = False,
        force_split: bool = False,
        probabilities: bool = False,
        overwrite: bool = False,
    ) -> RunResult:
        """Segment one CT with the loaded networks; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        from totalsegmentator_mlx.pipeline import required_models

        networks = self._networks
        if networks is None:
            raise RuntimeError("TotalSegmentator model is closed")
        request, targets = _case(
            image_path, output_dir, classes=classes, mode=mode, model_part=model_part,
            roi_subset=roi_subset, robust_crop=robust_crop, body_seg=body_seg,
            force_split=force_split, probabilities=probabilities, overwrite=overwrite,
        )
        models = required_models(request.task_ids, request.crop_task)
        if models not in self._weights:
            self._weights[models] = run_weights(models, self._weights_path)
        folder, revision = self._weights[models]
        return _segment(request, targets, folder, revision, networks, precision=self._precision)

    def close(self) -> None:
        """Release the networks; later :meth:`run` calls raise ``RuntimeError``."""
        if self._networks is not None:
            self._networks.close()
            self._networks = None

    def __enter__(self) -> TotalSegmentatorModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *,
    weights_path: PathLike | None = None,
    precision: Precision = CT_PRECISION,
) -> TotalSegmentatorModel:
    """Load TotalSegmentator once to segment several CTs, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have the meanings they have in :func:`run`.
    Close the returned model, or use it as a context manager, to release its networks.
    """
    return TotalSegmentatorModel(weights_path=weights_path, precision=precision)


def _case(
    image_path: PathLike,
    output_dir: PathLike,
    *,
    classes: Sequence[str] | None,
    mode: Mode,
    model_part: str | None,
    roi_subset: Sequence[str] | None,
    robust_crop: bool,
    body_seg: bool,
    force_split: bool,
    probabilities: bool,
    overwrite: bool,
) -> tuple[Request, dict[str, Path]]:
    """Check one CT's arguments and output targets without weights or MLX."""
    from totalsegmentator_mlx.pipeline import load_request, plan_request

    # Validate pure options before touching the filesystem or reading the scan.
    plan = plan_request(
        mode=mode, model_part=model_part, classes=classes, roi_subset=roi_subset,
        robust_crop=robust_crop, body_seg=body_seg, force_split=force_split,
        probabilities=probabilities,
    )
    image = input_file("image_path", image_path)
    request = load_request(
        image,
        plan,
        mode=mode,
        filter_labels=plan[2] is not None or classes is not None,
        force_split=force_split,
        probabilities=probabilities,
    )
    targets = output_targets(output_dir, OUTPUT_FILES, overwrite=overwrite, inputs=[image])
    return request, targets


def _segment(
    request: Request,
    targets: dict[str, Path],
    folder: Path,
    revision: str | None,
    networks: Networks,
    *,
    precision: Precision = CT_PRECISION,
) -> RunResult:
    """Admit the models, segment, then publish this run's files together."""
    from totalsegmentator_mlx.pipeline import check_models, run_request

    check_models(request.task_ids, folder, list(targets.values()), crop_task=request.crop_task)
    images = _CAPTURE.get()
    captured = request.image if images is not None else None
    labels, prediction = run_request(request, folder, networks)
    result = publish_result(
        labels, prediction, targets, request.selected, request.mode, revision, precision,
    )
    if images is not None and captured is not None:
        from totalsegmentator_mlx.geometry import load_ct, published_labels

        images[captured.path.resolve()] = load_ct(captured)
        images[targets["mask"].resolve()] = published_labels(labels)
    return result


def publish_result(
    labels: nib.Nifti1Image, prediction: NiftiPrediction | None, targets: dict[str, Path],
    selected: dict[int, str], mode: Mode, revision: str | None, precision: Precision,
) -> RunResult:
    """Publish the completed case and describe its model and label map."""
    from totalsegmentator_mlx.imageio import save_nifti

    writes: dict[Path, Callable[[Path], None]] = {
        targets["mask"]: lambda path: save_nifti(labels, path)
    }
    if prediction is not None:
        writes[targets["probabilities"]] = lambda path: _save_probabilities(prediction, path)
        writes[targets["probability_properties"]] = lambda path: _save_properties(
            prediction, path
        )
    with measure_stage("writing"):
        publish(writes, remove=[path for path in targets.values() if path not in writes])
    roles = [role for role, path in targets.items() if path in writes]
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[{"value": number, "name": name} for number, name in selected.items()],
        )
    }
    if prediction is not None:
        # nnU-Net's reader grid of the resampled RAS CT, which is not written.
        artifacts["probabilities"] = artifact(kind="scalar_field", coordinate_space="unresolved")
    return {
        "outputs": {role: targets[role].as_posix() for role in roles},
        "artifacts": artifacts,
        "details": {
            "weights_revision": revision,
            "backend": "metal",
            "mode": mode,
            "source_profile": SOURCE_PROFILE,
            "precision": precision,
            "folds": [0],
            "labels": [{"name": name, "value": number} for number, name in LABELS.items()],
        },
    }


def _save_probabilities(prediction: NiftiPrediction, path: Path) -> None:
    # A handle keeps NumPy from appending ".npz" to the staging name.
    with path.open("wb") as handle:
        np.savez_compressed(handle, probabilities=prediction.probabilities)


def _save_properties(prediction: NiftiPrediction, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(prediction.properties, handle)
