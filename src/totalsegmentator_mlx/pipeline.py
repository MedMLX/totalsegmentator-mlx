"""CT workflow tiers, auxiliary crops and restoration to the original NIfTI grid."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.timing import measure_stage
from medmlx_core.volumes import read_volume

from totalsegmentator_mlx.geometry import (
    Labels,
    RestorationGrid,
    Scan,
    canonical_ct,
    crop_ct,
    join_slabs,
    resample_ct,
    source_labels,
    split_ct,
)
from totalsegmentator_mlx.labels import BODY_MODEL, QUALITY_MODELS
from totalsegmentator_mlx.localization import (
    BODY_MARGIN_MM,
    ROI_MARGIN_MM,
    clean_body,
    localization_mask,
)
from totalsegmentator_mlx.models import (
    MODEL_FILES,
    TASK_SPACING,
    Mode,
    model_folder,
    model_labels,
    select_labels,
    select_models,
    validate_models,
)
from totalsegmentator_mlx.output import add_label_table, merge_part

if TYPE_CHECKING:
    from nnunet_mlx import NiftiPrediction

    from totalsegmentator_mlx.engine import Networks

# Stage messages ("Predicting Dataset291", ...) at INFO; the CLI prints them.
_log = logging.getLogger("totalsegmentator_mlx")


def _infer_parts(
    slabs: Sequence[nib.Nifti1Image],
    root: Path,
    task_ids: tuple[int, ...],
    networks: Networks,
    *,
    probabilities: bool,
) -> tuple[list[Labels], NiftiPrediction | None]:
    """Predict prepared slabs directly and merge local labels in the original task order.

    Probability runs admit one model and one unsplit slab (``check_request``). Their
    arrays and reader/crop properties come from nnU-Net's in-memory boundary.
    """
    combined = [np.zeros(slab.shape, dtype=np.uint8, order="F") for slab in slabs]
    def merge_task(part_labels: Sequence[Labels], part_task_id: int) -> None:
        for labels, local in zip(combined, part_labels, strict=True):
            merge_part(labels, local, part_task_id)

    prediction: NiftiPrediction | None = None
    if probabilities or len(task_ids) <= 1:
        for task_id in task_ids:
            _log.info("Predicting Dataset%d", task_id)
            folder = model_folder(root, task_id)
            if probabilities:
                prediction = networks.predict_probabilities(slabs[0], folder, task_id)
                images = [prediction.segmentation]
            else:
                images = networks.predict_images(slabs, folder, task_id)
            merge_task([cast(Labels, np.asanyarray(image.dataobj)) for image in images], task_id)
        return combined, prediction

    # Overlap CPU merging of part k with Metal loading and inference for part k+1.
    with ThreadPoolExecutor(max_workers=1) as merger:
        pending: Future[None] | None = None
        try:
            for task_id in task_ids:
                _log.info("Predicting Dataset%d", task_id)
                folder = model_folder(root, task_id)
                images = networks.predict_images(slabs, folder, task_id)
                part_labels = [cast(Labels, np.asanyarray(image.dataobj)) for image in images]
                if pending is not None:
                    previous, pending = pending, None
                    previous.result()
                pending = merger.submit(merge_task, part_labels, task_id)
        finally:
            if pending is not None:
                pending.result()
    return combined, prediction


def _from_first_kept_part(task_ids: tuple[int, ...], kept: dict[int, str]) -> tuple[int, ...]:
    """Drop leading parts that predict none of the labels a class filter keeps.

    Later parts overwrite earlier nonzero labels and the filter zeroes every label
    outside ``kept``, so such a part cannot change the filtered result.
    """
    names = set(kept.values())
    for index, task_id in enumerate(task_ids):
        if names.intersection(model_labels(task_id).values()):
            return task_ids[index:]
    return task_ids


def _segment_grid(
    source: nib.Nifti1Image,
    root: Path,
    task_ids: tuple[int, ...],
    networks: Networks,
    *,
    force_split: bool,
    probabilities: bool,
    kept: dict[int, str] | None = None,
) -> tuple[nib.Nifti1Image, NiftiPrediction | None]:
    """Run models sharing one spacing and restore uint8 labels to the source grid.

    The CT is reoriented to RAS, resampled to the models' isotropic grid,
    split into slabs when required, merged in model order and restored with
    nearest-neighbor labels to the source shape, affine and header. When a class
    filter keeps only ``kept``, leading parts that predict none of those labels are
    skipped; the slab split still follows the full ``task_ids``.
    """
    _log.info("Preparing CT")
    canonical = canonical_ct(source)
    grid = RestorationGrid.from_images(canonical, source)
    del source
    run_ids = task_ids if kept is None else _from_first_kept_part(task_ids, kept)
    first_task = run_ids[0]
    spacing = TASK_SPACING[first_task]

    @measure_stage("preprocessing")
    def prepare() -> tuple[nib.Nifti1Image, tuple[nib.Nifti1Image, ...]]:
        """Resample and check the model grid before prediction."""
        nonlocal canonical
        prepared = resample_ct(canonical, spacing)
        del canonical
        slabs = split_ct(prepared, force_split=force_split, multimodel=len(task_ids) > 1)
        if probabilities and len(slabs) != 1:
            raise InvalidInputError("probabilities require an unsplit input")
        return prepared, slabs

    zooms = np.asarray(canonical.header.get_zooms(), dtype=np.float64)
    # Validate forced splits and undersized grids before loading weights.
    overlap = (
        not force_split
        and np.any(zooms != spacing)
        and np.all(np.rint(np.asarray(canonical.shape) * (zooms / spacing)) >= 1)
    )
    if overlap:
        preparation = networks.prepare_first(
            model_folder(root, first_task), first_task, prepare, warmup=not probabilities
        )
    else:
        preparation = nullcontext(prepare())
    with preparation as (prepared, slabs):
        combined, prediction = _infer_parts(
            slabs, root, run_ids, networks, probabilities=probabilities
        )
    labels = join_slabs(combined, prepared.shape)
    if task_ids == (BODY_MODEL,):
        # Upstream cleans body components on the 6 mm grid before restoration.
        zooms = nib.Nifti1Image(labels, prepared.affine).header.get_zooms()
        labels = clean_body(labels, zooms)
    _log.info("Restoring source grid")
    return grid.restore(labels), prediction


def _same_path(first: Path, second: Path) -> bool:
    """Compare names and existing inodes, including symlink and hard-link aliases."""
    return first.resolve() == second.resolve() or (
        first.is_file() and second.is_file() and first.samefile(second)
    )


@dataclass
class Request(Scan):
    """Segmentation arguments checked by ``check_request``; model folders are not checked yet."""

    mode: Mode
    task_ids: tuple[int, ...]
    crop_task: int | None
    roi: dict[int, str] | None
    selected: dict[int, str]
    filter_labels: bool
    force_split: bool
    probabilities: bool


def _names(name: str, value: Sequence[str] | None) -> list[str] | None:
    """Return structure names as a list; a bare string or a non-string item is rejected."""
    if value is None:
        return None
    items = cast(object, value)
    if isinstance(items, str) or not isinstance(items, (list, tuple)):
        raise InvalidInputError(f"{name} must be a list of canonical structure names")
    names = cast(list[object] | tuple[object, ...], items)
    if not all(isinstance(item, str) for item in names):
        raise InvalidInputError(f"{name} must be a list of canonical structure names")
    return [str(item) for item in names]


type RequestPlan = tuple[tuple[int, ...], int | None, dict[int, str] | None, dict[int, str]]


def plan_request(
    *,
    mode: Mode = "standard",
    model_part: str | None = None,
    classes: Sequence[str] | None = None,
    roi_subset: Sequence[str] | None = None,
    robust_crop: bool = False,
    body_seg: bool = False,
    force_split: bool = False,
    probabilities: bool = False,
) -> RequestPlan:
    """Select the networks and output labels using only the requested options."""
    flags = {
        "robust_crop": robust_crop,
        "body_seg": body_seg,
        "force_split": force_split,
        "probabilities": probabilities,
    }
    for name, flag in flags.items():
        if not isinstance(cast(object, flag), bool):
            raise InvalidInputError(f"{name} must be true or false")
    roi_names = _names("roi_subset", roi_subset)
    roi = None if roi_names is None else select_labels(roi_names)
    if roi is not None and (classes is not None or model_part is not None or body_seg):
        raise InvalidInputError(
            "roi_subset cannot be combined with classes, model_part or body_seg"
        )
    if robust_crop and roi is None:
        raise InvalidInputError("robust_crop requires roi_subset")
    task_ids = select_models(mode, model_part, roi)
    crop_task = None
    if roi is not None:
        crop_task = QUALITY_MODELS["fast" if robust_crop else "coarse"]
    elif body_seg:
        crop_task = BODY_MODEL
    if probabilities and (len(task_ids) != 1 or crop_task is not None):
        raise InvalidInputError(
            "probabilities require one model (fast, coarse or one model_part) and no crop"
        )
    if probabilities and force_split:
        raise InvalidInputError("probabilities cannot be combined with force_split")
    class_names = _names("classes", classes)
    if roi is not None:
        selected = roi
    elif model_part is not None:
        # Restrict support to the selected part's canonical names while keeping global output IDs.
        part_names = tuple(model_labels(task_ids[0]).values())
        selected = select_labels(part_names if class_names is None else class_names)
        if class_names is not None:
            missing = set(selected.values()).difference(part_names)
            if missing:
                raise InvalidInputError(
                    f"model_part={model_part!r} does not predict: {', '.join(sorted(missing))}"
                )
    else:
        selected = select_labels(class_names)
    return task_ids, crop_task, roi, selected


def load_request(
    image_path: Path,
    plan: RequestPlan,
    *,
    mode: Mode,
    filter_labels: bool,
    force_split: bool,
    probabilities: bool,
) -> Request:
    """Read and admit ``image_path`` for an already-planned segmentation request."""
    if not image_path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"image_path must be a .nii or .nii.gz file: {image_path}")
    with measure_stage("preprocessing"):
        image = read_volume(image_path, role="image_path", dtype=None)
    task_ids, crop_task, roi, selected = plan
    return Request(
        _volume=image,
        mode=mode,
        task_ids=task_ids,
        crop_task=crop_task,
        roi=roi,
        selected=selected,
        filter_labels=filter_labels,
        force_split=force_split,
        probabilities=probabilities,
    )


def check_request(
    image_path: Path,
    *,
    mode: Mode = "standard",
    model_part: str | None = None,
    classes: Sequence[str] | None = None,
    roi_subset: Sequence[str] | None = None,
    robust_crop: bool = False,
    body_seg: bool = False,
    force_split: bool = False,
    probabilities: bool = False,
) -> Request:
    """Check every ``run`` option that needs no model folder, reading and admitting the CT.

    Call this before downloading weights so a bad argument fails without network or
    model work. Output paths are checked by the caller.

    Raises:
        InvalidInputError: Invalid options or booleans, or an unreadable or non-NIfTI CT.
    """
    plan = plan_request(
        mode=mode, model_part=model_part, classes=classes, roi_subset=roi_subset,
        robust_crop=robust_crop, body_seg=body_seg, force_split=force_split,
        probabilities=probabilities,
    )
    return load_request(
        image_path,
        plan,
        mode=mode,
        filter_labels=plan[2] is not None or classes is not None,
        force_split=force_split,
        probabilities=probabilities,
    )


def required_models(task_ids: tuple[int, ...], crop_task: int | None) -> tuple[int, ...]:
    """Return every model a request loads once, with its crop localizer first."""
    return task_ids if crop_task is None else tuple(dict.fromkeys((crop_task, *task_ids)))


def check_models(
    task_ids: tuple[int, ...], root: Path, outputs: Sequence[Path], *, crop_task: int | None = None,
) -> None:
    """Admit the request's model folders and keep ``outputs`` off their files.

    Raises:
        AssetNotReadyError: A required converted model is missing or mismatched.
        InvalidInputError: An output is one of the model files.
    """
    validate_models(root, required_models(task_ids, crop_task))
    filenames = (*MODEL_FILES, "conversion.json", "fold_0/checkpoint_final.pth")
    folders = {model_folder(root, task) for task in TASK_SPACING}
    folders.update(root / str(task) for task in TASK_SPACING)
    assets = {folder / name for folder in folders for name in filenames}
    if any(_same_path(output, asset) for output in outputs for asset in assets):
        raise InvalidInputError("Output must not overwrite a model asset")


def run_request(
    request: Request, root: Path, networks: Networks
) -> tuple[nib.Nifti1Image, NiftiPrediction | None]:
    """Segment a checked request whose models ``check_models`` admitted.

    The CT (finite, 3D, Hounsfield units, millimeter or unspecified spatial units) is
    reoriented to RAS, resampled linearly to the model grid (1.5, 3 or 6 mm)
    and staged as int32. No intensity clipping or normalization happens in this package;
    the staged values go to the nnunet-mlx engine as they are. Labels are restored by
    nearest neighbor to the input shape, affine and orientation. The label image is
    NIfTI-1 with a copy of the input header (data type uint8) and the upstream Caret label
    table as a header extension. Label IDs are the ``total`` task's global IDs 1-117
    (0 is background; see ``labels.LABELS``).

    ``mode`` selects the upstream ``total`` task tier: ``standard`` runs the five 1.5 mm
    parts (291-295), ``fast`` the 3 mm model (297, upstream --fast) and ``coarse`` the
    6 mm model (298, upstream --fastest). ``classes`` filters the full result after
    inference.

    ``roi_subset`` follows upstream: a rough 6 mm total segmentation (3 mm 297 with
    ``robust_crop``) locates the named structures, the CT is cropped to them plus 20 mm,
    and other labels are removed. Standard mode runs only the parts containing those
    structures; fast and coarse each run their one model. ``body_seg`` instead crops to
    the Dataset300 body mask plus 3 mm. Crops are restored by zero filling. An empty
    localization returns an all-zero image with the source affine and the label table
    but not the source header, without running the requested models.

    Returns:
        The label image, and the probability prediction when the request asked for it.

    Raises:
        ModelExecutionError: Metal is unavailable or a restored grid or label map is invalid.
    """
    task_ids, crop_task, roi = request.task_ids, request.crop_task, request.roi
    kept = request.selected if request.filter_labels else None
    prediction: NiftiPrediction | None = None
    if crop_task is None:
        result, prediction = _segment_grid(
            request.take(),
            root,
            task_ids,
            networks,
            force_split=request.force_split,
            probabilities=request.probabilities,
            kept=kept,
        )
    else:
        source = request.take()
        _log.info("Localizing body" if roi is None else "Localizing ROI subset")
        rough, _ = _segment_grid(
            source, root, (crop_task,), networks, force_split=False, probabilities=False
        )
        mask = localization_mask(np.asanyarray(rough.dataobj), None if roi is None else set(roi))
        if not mask.any():
            # Upstream returns a header-free empty image for an empty crop.
            result = nib.Nifti1Image(np.zeros(source.shape, dtype=np.uint8), source.affine)
        else:
            margin = BODY_MARGIN_MM if roi is None else ROI_MARGIN_MM
            cropped, box = crop_ct(source, mask, margin)
            part, _ = _segment_grid(
                cropped,
                root,
                task_ids,
                networks,
                force_split=request.force_split,
                probabilities=False,
                kept=kept,
            )
            labels = np.zeros(source.shape, dtype=np.uint8)
            labels[box] = np.asanyarray(part.dataobj)
            result = source_labels(labels, source)
    return finish_labels(result, request.selected, request.filter_labels), prediction


def finish_labels(
    result: nib.Nifti1Image, selected: dict[int, str], filter_labels: bool,
) -> nib.Nifti1Image:
    """Apply the requested class filter and attach its global label table."""
    if filter_labels:
        result = filter_mask(result, selected)
    add_label_table(result, selected)
    return result


def filter_mask(result: nib.Nifti1Image, selected: dict[int, str]) -> nib.Nifti1Image:
    """Zero labels outside the requested subset without changing the grid."""
    values = np.asanyarray(result.dataobj)
    lookup = np.zeros(256, dtype=np.uint8)
    indices = np.fromiter(selected, dtype=np.uint8, count=len(selected))
    lookup[indices] = indices
    return nib.Nifti1Image(lookup[values], result.affine, result.header)
