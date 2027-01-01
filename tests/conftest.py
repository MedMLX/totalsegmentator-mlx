"""External CT and model-metadata fixtures."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from nifti_io import load_nifti
from numpy.typing import NDArray

from totalsegmentator_mlx.models import TASK_SPACING, model_labels


@pytest.fixture(scope="session")
def ct_data() -> NDArray[np.float32]:
    """Read the external HCC-TACE-Seg HCC_063 contrast image."""
    default = Path.home() / ".cache" / "medmlx" / "test-data" / "hcc_063_ct.nii.gz"
    path = Path(os.environ.get("MEDMLX_TEST_CT", str(default)))
    if not path.is_file():
        pytest.skip(f"Missing CT test fixture: {path}")
    return np.asarray(load_nifti(path).dataobj, dtype=np.float32)


@pytest.fixture
def model_root(tmp_path: Path) -> Path:
    """Model root with placeholder checkpoint files and matching metadata for every model used.

    The folders pass admission (``validate_models``) but hold no real network, so tests
    must stub the engine.
    """
    return _write_model_root(tmp_path / "models")


@pytest.fixture(scope="module")
def geometry_model_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share model metadata across generated geometry examples that only read it."""
    return _write_model_root(tmp_path_factory.mktemp("geometry-models"))


def _write_model_root(root: Path) -> Path:
    """Write the shared metadata for the controlled predictors."""
    for task_id in TASK_SPACING:
        labels = model_labels(task_id)
        folder = root / str(task_id)
        weights = folder / "fold_0" / "checkpoint_final" / "weights.safetensors"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"weights")
        (weights.parent / "state.json").write_text("{}")
        (folder / "plans.json").write_text(json.dumps({"dataset_name": f"Dataset{task_id}_CT"}))
        (folder / "dataset.json").write_text(
            json.dumps(
                {
                    "channel_names": {"0": "CT"},
                    "labels": {"background": 0, **{name: value for value, name in labels.items()}},
                }
            )
        )
    return root
