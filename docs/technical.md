# Technical notes

## Example images

The README shows two views of one [autoPET-III-Lite](https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite)
scan ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
The [v0.4.2 example](https://github.com/MedMLX/totalsegmentator-mlx/blob/v0.4.2/docs/example.png)
pairs the autoPET surfaces with an axial slice from [AMOS22](https://zenodo.org/records/7262581)
by Yuanfeng Ji and colleagues ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

## M1 Max latency and memory

Six paired rounds compared the public `run()` with 0.3.0
(`40a2e07`) on an Apple M1 Max (64 GiB, macOS 27.2.1), with the same
lockfile and released weights. Both revisions used Python 3.13.18, MLX 0.32.4
and nnunet-mlx 0.9.0. Each fresh process ran one cold call followed by two
warm calls. The calls include CT reads, per-part model loading, inference
and mask publication.

| HCC-TACE-Seg case | Cold call, s | Warm call, s | Peak process, MiB | Peak MLX, MiB |
| --- | ---: | ---: | ---: | ---: |
| HCC_074 fast (512 × 512 × 185) | 2.160 → 1.746 | 1.693 → 1.448 | 7,884 → 7,890 | 5,345 → 5,345 |
| HCC_039 standard (512 × 512 × 77) | 4.707 → 4.398 | 4.191 → 4.104 | 5,905 → 5,960 | 3,818 → 3,818 |

The table reports medians. The standard warm interval reached into the
2% minimum-effect band. The largest fast-mode process peaks were 8.07 GiB
for 0.3.0 and 8.08 GiB for the port.

## Upstream parity

The CT, MRI and subtask pipelines follow TotalSegmentator 2.18.0. Inputs are
resampled linearly to the model grid, upstream's default since 2.16. Every
`total` and `total_mr` model is tiled with step 0.8 at each resolution; the
body model uses 0.5. Against 2.18.0 on CPU with default
settings, these masks had no differing voxels:

| Input | Runs |
| --- | --- |
| HCC-TACE-Seg HCC_063 CT, 512 × 512 × 99 | Standard, fast, coarse, `liver_lesions` |
| autoPET FDG whole-body CT, 400 × 400 × 284 | Fast, coarse |
| Abdominal MRI, 320 × 260 × 72 | `total_mr` standard and fast |
