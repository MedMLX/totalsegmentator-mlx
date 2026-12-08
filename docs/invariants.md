# Source geometry invariants

## Slabs

A split model grid has depth `D >= 60`. Let `t = D // 3`. All intervals
below are half-open and use model-grid plane indices.

| Slab | Staged planes | Retained planes | Retained local planes |
| --- | --- | --- | --- |
| First | `[0, t + 20)` | `[0, t)` | `[0, t)` |
| Middle | `[t - 19, 2t + 20)` | `[t, 2t)` | `[19, 19 + t)` |
| Last | `[2t - 19, D)` | `[2t, D)` | `[19, 19 + D - 2t)` |

Adjacent slabs overlap by 39 planes. The retained intervals partition the
model grid, including when the depth leaves a remainder. A retained
plane's local index plus its slab start gives its original index. The
staging images carry the parent model affine. Placement uses array indices
through the join, with physical geometry assigned to the restored volume.

## Restoration and export

For a model axis of size `m` restored to `n > 1` voxels, the nearest index
for output voxel `i` is `floor(i * (m - 1) / (n - 1) + 0.5)` in exact
arithmetic. A singleton output axis selects index zero. The index is within
the model axis and reaches both endpoints when the restored axis has more
than one voxel. The generated tests compare binary64 sampling with SciPy.
[SciPy zoom coordinate convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.zoom.html)

The inverse orientation permutes the restored axes and reverses each flipped
index as `n - 1 - i`. Reversing an axis negates its affine column and adds
`(n - 1)` times the original column to the origin. These transformations
preserve the physical point and recover the source voxel order.

The published uint8 NIfTI uses the source shape. Its payload index is
`x + width * (y + height * z)`, which uniquely identifies each voxel.
The split path copies the qform, sform and codes of a millimeter NIfTI-1 source.
For meter or micron inputs the exported affine maps to the same physical
coordinates in millimeters, rounded to NIfTI-1 header precision.
[NiBabel NIfTI affine selection](https://nipy.org/nibabel/nifti_images.html#choosing-the-image-affine)

Run `z3 tests/proofs/geometry.smt2` to check the seven arithmetic obligations.
Run `python -m pytest tests/test_geometry.py -k 'seam_ownership or forced_split_export'`
to exercise actual array layouts, NIfTI read and write, and generated oblique
grids with controlled predictions.
