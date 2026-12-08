"""Typed NIfTI writing delegation and affine access."""

import io
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.volumes import save_nifti as save_nifti
from numpy.typing import NDArray


class ImageWriter(Protocol):
    """Declare the NiBabel methods used to serialize a NIfTI image."""

    def to_filename(self, filename: Path) -> None:
        """Write the image to a filename using its format."""
        ...

    def to_stream(self, io_obj: io.IOBase) -> None:
        """Serialize the complete single-file NIfTI to a stream."""
        ...


def spatial_affine(image: nib.Nifti1Image) -> NDArray[np.float64]:
    """Return the 4x4 voxel-to-world affine as float64, without converting units.

    The caller must interpret or validate the header's spatial units.
    """
    affine = image.affine
    if affine is None:
        raise InvalidInputError("NIfTI image requires a spatial affine")
    return np.asarray(affine, dtype=np.float64)


__all__ = ["ImageWriter", "save_nifti", "spatial_affine"]
