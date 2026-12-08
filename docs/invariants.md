# Source geometry and workflow invariants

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

## Resampling and restoration

`cubic_zoom` matches SciPy's 3D nearest-boundary cubic zoom (`order=3`,
`mode="nearest"`, 12-voxel edge pre-padding) on bounded X slabs for large
volumes (`halo = 40` along axis 0 before trimming to `[req_lo, req_hi)` and
shifting coordinates by `x_shift`). Every 4-tap stencil index stays inside
the retained slab buffer and addresses the exact global padded plane.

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

## Cropping, body cleanup, and part merging

- **`crop_ct`:** For a nonempty mask spanning `[first, last]` along an axis
  of size `S` and truncated voxel margin `pad >= 0`, `lower = max(0, first - pad)`
  and `upper = min(S, last + 1 + pad)`. The box is nonempty, contains
  `[first, last]`, and maps cropped voxel coordinates bijectively back to
  `[lower, upper)` while shifting the affine origin by `affine[:3, :3] @ lower`
  to preserve physical world coordinates.
- **`clean_body`:** `body_trunc` (`1`) keeps only the single largest 6-connected
  component (first on ties) via `medmlx_core.postprocess.keep_largest_component`.
  `body_extremities` (`2`) retains components whose voxel count `c` satisfies
  `c > 50000 / voxel_vol` and `c <= 1e10` (on the 6 mm grid, `voxel_vol = 216 mm^3`,
  so the cutoff lies strictly between 231 and 232 voxels).
- **`merge_part`:** Background (`0`) never overwrites `combined`, while any
  valid nonzero local label maps to its global ID (`1..117`) and overwrites
  earlier parts; across sequential parts, the last nonzero prediction wins.

## Export

The published uint8 NIfTI uses the source shape. Its payload index is
`x + width * (y + height * z)`, which uniquely identifies each voxel.
The split path copies the qform, sform and codes of a millimeter NIfTI-1 source.
For meter or micron inputs the exported affine maps to the same physical
coordinates in millimeters, rounded to NIfTI-1 header precision.
[NiBabel NIfTI affine selection](https://nipy.org/nibabel/nifti_images.html#choosing-the-image-affine)

Run `z3 -T:15 -smt2` on each proof in `tests/proofs/*.smt2`, or run
`python -m pytest tests/proofs/test_proofs.py`, to verify all SMT-LIB2
obligations. Run `python -m pytest tests/test_geometry.py -k 'seam_ownership or forced_split_export'`
to exercise actual array layouts, NIfTI read and write, and generated oblique
grids with controlled predictions.
