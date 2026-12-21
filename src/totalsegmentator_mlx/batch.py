"""Model-major CT inference with one network resident and file-backed case grids."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, cast

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike, input_file, output_targets
from medmlx_core.runtime import import_mlx
from medmlx_core.weights import model_folder as weights_folder
from medmlx_core.weights import weights_revision
from numpy.typing import NDArray

from totalsegmentator_mlx.engine import Networks
from totalsegmentator_mlx.geometry import (
    RestorationGrid,
    canonical_ct,
    load_ct,
    resample_ct,
    slab_ownership,
    split_ct,
)
from totalsegmentator_mlx.imageio import save_nifti
from totalsegmentator_mlx.medmlx import OUTPUT_FILES, RunResult, publish_result
from totalsegmentator_mlx.models import (
    CT_PRECISION,
    TASK_SPACING,
    Mode,
    Precision,
    check_precision,
    model_folder,
)
from totalsegmentator_mlx.output import merge_part
from totalsegmentator_mlx.pipeline import Request, check_models, check_request, finish_labels

if TYPE_CHECKING:
    from nnunet_mlx import ModelFolderPredictor


@dataclass(frozen=True)
class _Case:
    image: Path
    merged: Path
    shape: tuple[int, ...]
    grid: RestorationGrid
    targets: dict[str, Path]


@contextmanager
def _open_memmap(
    path: Path, *, mode: Literal["r", "r+", "w+"], shape: tuple[int, ...],
) -> Generator[NDArray[np.uint8]]:
    """Open a Fortran-order uint8 memmap and flush/close its backing descriptor on exit."""
    array = np.memmap(path, dtype=np.uint8, mode=mode, shape=shape, order="F")
    try:
        yield cast(NDArray[np.uint8], array)
    finally:
        if mode != "r":
            array.flush()
        backing = getattr(array, "_mmap", None)
        del array
        if backing is not None:
            backing.close()


def _stage(request: Request, targets: dict[str, Path], directory: Path) -> _Case:
    source = load_ct(request.image)
    canonical = canonical_ct(source)
    grid = RestorationGrid.from_images(canonical, source)
    image = resample_ct(canonical, TASK_SPACING[request.task_ids[0]])
    # Reject invalid forced splits before a network is loaded.
    split_ct(image, force_split=request.force_split, multimodel=len(request.task_ids) > 1)
    directory.mkdir()
    path = directory / "model-grid.nii"
    save_nifti(image, path)
    merged = directory / "labels.bin"
    with merged.open("wb") as handle:
        handle.truncate(prod(image.shape))
    return _Case(path, merged, image.shape, grid, targets)


def _predict_group(
    predictor: ModelFolderPredictor, cases: list[_Case], task: int, *,
    force_split: bool, multimodel: bool,
) -> None:
    for case in cases:
        image = nib.Nifti1Image.from_filename(case.image, mmap=False)
        slabs = split_ct(image, force_split=force_split, multimodel=multimodel)
        ownership = slab_ownership(case.shape[2], len(slabs))
        with _open_memmap(case.merged, mode="r+", shape=case.shape) as merged:
            for slab, (interior, destination) in zip(slabs, ownership, strict=True):
                predicted = predictor.predict_nifti(slab)
                local = np.asanyarray(predicted.dataobj)
                merge_part(merged[:, :, destination], local[:, :, interior], task)
                del predicted, local
        del slabs, image


def run_batch(
    *, image_paths: Sequence[PathLike], output_dirs: Sequence[PathLike],
    weights_path: PathLike | None = None, classes: Sequence[str] | None = None,
    mode: Mode = "standard", model_part: str | None = None, force_split: bool = False,
    precision: Precision = CT_PRECISION, overwrite: bool = False,
    workspace_dir: PathLike | None = None,
) -> list[RunResult]:
    """Segment a cohort in model order and return one result per input CT.

    All cases use the same label-only settings. Each selected network processes every
    prepared CT before the next network loads. Temporary files occupy about five bytes
    per model-grid voxel and are removed when the call exits. Each case's mask is
    published atomically. The input order determines the order of returned results.
    """
    check_precision(precision)
    if isinstance(image_paths, (str, bytes)) or isinstance(output_dirs, (str, bytes)):
        raise InvalidInputError("image_paths and output_dirs must be sequences of paths")
    if not image_paths or len(image_paths) != len(output_dirs):
        raise InvalidInputError("Provide one output directory per CT in a nonempty cohort")
    inputs = [input_file("image_path", image) for image in image_paths]
    reserved = list(inputs)
    outputs: list[dict[str, Path]] = []
    for directory in output_dirs:
        targets = output_targets(directory, OUTPUT_FILES, overwrite=overwrite, inputs=reserved)
        reserved.extend(targets.values())
        outputs.append(targets)

    def admit(path: Path) -> Request:
        return check_request(
            path, classes=classes, mode=mode, model_part=model_part, force_split=force_split,
        )

    with TemporaryDirectory(prefix="totalsegmentator-", dir=workspace_dir) as workspace:
        base = Path(workspace)
        # Stage one scan at a time. Only the task plan and restoration grids
        # survive staging, and all inputs must validate before any download.
        first = admit(inputs[0])
        task_ids, selected = first.task_ids, first.selected
        staged = [_stage(first, outputs[0], base / "0")]
        del first
        for index in range(1, len(inputs)):
            staged.append(_stage(admit(inputs[index]), outputs[index], base / str(index)))

        if weights_path is None:
            import_mlx()
        root = weights_folder("totalsegmentator", weights_path)
        check_models(task_ids, root, [path for group in outputs for path in group.values()])
        revision = weights_revision(root)
        networks = Networks(retain=False, precision=precision)
        try:
            for task in task_ids:
                predict = partial(
                    _predict_group, cases=staged, task=task, force_split=force_split,
                    multimodel=len(task_ids) > 1,
                )
                networks.with_part(model_folder(root, task), task, predict)
        finally:
            networks.close()

        results: list[RunResult] = []
        for case in staged:
            with _open_memmap(case.merged, mode="r", shape=case.shape) as labels:
                restored = case.grid.restore(labels)
            final = finish_labels(restored, selected, classes is not None)
            result = publish_result(final, None, case.targets, selected, mode, revision, precision)
            results.append(result)
            del restored, final
        return results
