"""NIfTI writing delegation and affine access."""

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import save_nifti as save_nifti
from numpy.typing import NDArray


def spatial_affine(image: nib.Nifti1Image) -> NDArray[np.float64]:
    """Return the 4x4 voxel-to-world affine as float64, without converting units.

    The caller must interpret or validate the header's spatial units.
    """
    affine = image.affine
    if affine is None:
        raise InvalidInputError("NIfTI image requires a spatial affine")
    return np.asarray(affine, dtype=np.float64)


__all__ = ["save_nifti", "spatial_affine"]
