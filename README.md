<div align="center">

# TotalSegmentator

Segment 117 CT structures, 50 MRI structures, and 25 clinical subtasks with TotalSegmentator v2.

[![PyPI](https://img.shields.io/pypi/v/totalsegmentator-mlx)](https://pypi.org/project/totalsegmentator-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/totalsegmentator-mlx)](https://pypi.org/project/totalsegmentator-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/totalsegmentator-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/totalsegmentator-mlx/blob/v0.6.3/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/totalsegmentator-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/totalsegmentator-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/totalsegmentator-mlx/main/docs/autopet.png" alt="TotalSegmentator v2 on one CT scan, with 3D surfaces on the left and an axial slice with organ labels on the right" width="100%"></a>

<sub>3D surfaces and axial labels from one [autoPET-III-Lite](https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite) CT ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). Standard mode at 1.5 mm, with surfaces smoothed for display.</sub>

[Model guide](https://medmlx.org/models/totalsegmentator-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/totalsegmentator-mlx) · [Original model](https://github.com/wasserth/TotalSegmentator)

</div>

| Input | Output |
| :--- | :--- |
| 3D CT or MRI · NIfTI | Multilabel mask on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `totalsegmentator` | 824 MB | 5.0 GB | Standard mode, 768×768×101 abdominal CT |
| `totalsegmentator-mr` | 335 MB | 2.46 GB | Standard mode, 320×260×72 abdominal MRI |
| `totalsegmentator-liver-segments` | 190 MB | 2.68 GB | 512×512×99 abdominal CT |
| `totalsegmentator-liver-segments-mr` | 189 MB | 1.80 GB | 320×260×72 abdominal MRI |
| `totalsegmentator-liver-lesions` | 190 MB | 2.72 GB | 512×512×99 abdominal CT |
| `totalsegmentator-liver-lesions-mr` | 190 MB | 2.35 GB | 320×260×72 abdominal MRI |
| `totalsegmentator-cerebral-bleed` | 241 MB | 2.86 GB | 140×140×84 head CT crop |
| `totalsegmentator-pleural-effusion` | 191 MB | 2.19 GB | 240×200×170 chest CT |
| `totalsegmentator-vertebrae-mr` | 123 MB | 2.44 GB | 320×260×72 abdominal MRI |
| `totalsegmentator-kidney-cysts` | 190 MB | 2.56 GB | 512×512×99 abdominal CT |
| `totalsegmentator-trunk-cavities` | 125 MB | 2.26 GB | 512×512×99 abdominal CT |
| `totalsegmentator-body` | 191 MB | 2.32 GB | 256×256×99 abdominal CT crop |
| `totalsegmentator-body-mr` | 145 MB | 3.18 GB | 256×256×72 abdominal MRI |
| `totalsegmentator-lung-vessels` | 190 MB | 2.77 GB | 160×140×120 chest CT crop |
| `totalsegmentator-lung-nodules` | 476 MB | 3.32 GB | 160×140×120 chest CT crop |
| `totalsegmentator-head-glands-cavities` | 190 MB | 2.49 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-head-muscles` | 190 MB | 2.80 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-headneck-bones-vessels` | 190 MB | 2.96 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-headneck-muscles` | 313 MB | 2.96 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-oculomotor-muscles` | 190 MB | 2.93 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-craniofacial-structures` | 190 MB | 2.94 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-abdominal-muscles` | 133 MB | 3.08 GB | 256×256×99 abdominal CT crop |
| `totalsegmentator-ventricle-parts` | 191 MB | 3.31 GB | 144×144×96 head/neck CT crop |
| `totalsegmentator-hip-implant` | 191 MB | 3.28 GB | 180×160×110 pelvic CT crop |
| `totalsegmentator-breasts` | 125 MB | 2.31 GB | 160×140×120 chest CT crop |
| `totalsegmentator-vertebrae-body` | 125 MB | 2.32 GB | 256×256×99 abdominal CT crop |
| `totalsegmentator-teeth` | 313 MB | 2.79 GB | 144×144×96 head/neck CT crop |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "totalsegmentator-mlx>=0.6.3"
```

## Run

```python
from totalsegmentator_mlx import run

result = run(image_path="ct.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

The weights each run needs download from `MedMLX/totalsegmentator-mlx` on first use: 66 MB for
`fast` or `coarse`, and 624 MB for `standard`. `medmlx setup totalsegmentator` downloads all of
them ahead of time. For local weights, pass the downloaded bundle folder as `weights_path`.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One finite 3D CT in NIfTI-1 or NIfTI-2, in Hounsfield units |
| `output_dir` | Directory for `mask.nii.gz` (and the probability files) |
| `weights_path` | Optional root of the model folders below |
| `mode` | `standard` (default, five 1.5 mm parts), `fast` (3 mm model, upstream `--fast`) or `coarse` (6 mm model, upstream `--fastest`) |
| `classes` | Structure names to keep after inference; label IDs stay global. Standard mode skips the parts before the first one that predicts any of them |
| `model_part` | One standard part: `organs`, `vertebrae`, `cardiac`, `muscles` or `ribs` |
| `roi_subset` | Locate these structures, crop to them plus 20 mm and drop other labels |
| `robust_crop` | Locate `roi_subset` with the 3 mm model instead of the 6 mm one |
| `body_seg` | Crop to the Dataset300 body model plus 3 mm |
| `force_split` | Use upstream's three overlapping slabs even for smaller volumes |
| `probabilities` | Also write `probabilities.npz` and `probabilities.pkl` for one uncropped model |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |
| `precision` | `fast-fp32` (default for the `total` task) or `fast-fp16`, Metal/NAX convolutions; `source-fp32` (default for `total_mr` and every subtask but `lung_nodules`) keeps the pinned PyTorch CPU float32 operation order |

- **Cropping:** with `roi_subset`, standard mode runs only the parts that contain those
  structures. `roi_subset` cannot be combined with `classes`, `model_part` or `body_seg`, and
  `robust_crop` requires `roi_subset`. Cropped regions are restored by zero filling; an
  empty localization returns an empty mask.
- **Units:** spatial units may be millimeters, meters, microns or unspecified.
- **Mask:** a uint8 NIfTI-1 with global labels 1–117 (0 background) on the input grid,
  with the upstream label table as a header extension.
- **Probabilities:** float32 local-label probabilities on the model reader's grid, with
  nnU-Net's geometry and crop properties in the `.pkl` beside them.
- **Return value:** `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`,
  plus the `probabilities` and `probability_properties` roles when requested. The mask
  artifact is a label map on the input grid whose labels are the structures the run can
  write; `details` holds run metadata.
- **Errors:** invalid inputs raise `InvalidInputError`; missing or mismatched weights
  raise `AssetNotReadyError`.

### Model folders

A local `weights_path` holds one folder per dataset, each with `plans.json`,
`dataset.json` and `fold_0/checkpoint_final/` containing `state.json` and
`weights.safetensors`. Only the folders the chosen options use are required, and a
single model folder can be passed directly when only that dataset is needed.

| Folder | Model | Used by |
| --- | --- | --- |
| `291/`–`295/` | five 1.5 mm parts | `standard` |
| `297/` | 3 mm total model | `fast`; `roi_subset` with `robust_crop` |
| `298/` | 6 mm total model | `coarse`; `roi_subset` |
| `300/` | 6 mm body model | `body_seg` |

### Subtasks

Twenty-six Apache-2.0 TotalSegmentator v2 subtasks live under `totalsegmentator_mlx.tasks`.
Each module exposes `run` and `load_model`, and downloads only the folders it needs from
`MedMLX/totalsegmentator-mlx`.

| MedMLX model | Module | Input | Structures | Folders |
| :--- | :--- | :--- | :--- | :--- |
| `totalsegmentator-mr` | `mr` | 3D MRI | 50 whole-body structures (`standard`, `fast`, `coarse`, `classes`, `roi_subset`) | `850`–`853` |
| `totalsegmentator-body` | `body` | 3D CT (HU) | Body trunk and extremities (`standard` 1.5 mm or `fast` 6 mm) | `299`, `300` |
| `totalsegmentator-body-mr` | `body_mr` | 3D MRI | Body trunk and extremities (`standard` 1.5 mm or `fast` 6 mm) | `597`, `598` |
| `totalsegmentator-liver-segments` | `liver_segments` | 3D CT (HU) | 8 Couinaud liver segments (I–VIII) | `570`, `298` |
| `totalsegmentator-liver-segments-mr` | `liver_segments_mr` | 3D MRI | 8 Couinaud liver segments (I–VIII) | `576`, `852` |
| `totalsegmentator-liver-lesions` | `liver_lesions` | 3D CT (HU) | Liver lesions | `591`, `297` |
| `totalsegmentator-liver-lesions-mr` | `liver_lesions_mr` | 3D MRI | Liver lesions | `589`, `852` |
| `totalsegmentator-cerebral-bleed` | `cerebral_bleed` | 3D head CT (HU) | Intracerebral hemorrhage | `150`, `298` |
| `totalsegmentator-pleural-effusion` | `pleural_effusion` | 3D chest CT (HU) | Lung, pleural effusion, pericardial effusion | `315`, `298` |
| `totalsegmentator-vertebrae-mr` | `vertebrae_mr` | 3D MRI | 25 vertebrae (C1–L5) and sacrum | `756` |
| `totalsegmentator-kidney-cysts` | `kidney_cysts` | 3D CT (HU) | Left and right kidney cysts | `789`, `298` |
| `totalsegmentator-trunk-cavities` | `trunk_cavities` | 3D CT (HU) | Abdominal cavity, thoracic cavity, pericardium, mediastinum | `343` |
| `totalsegmentator-lung-vessels` | `lung_vessels` | 3D chest CT (HU) | Pulmonary airways, airway walls, arteries, veins | `117`, `297` |
| `totalsegmentator-lung-nodules` | `lung_nodules` | 3D chest CT (HU) | Lungs and pulmonary nodules (ResEncUNet) | `913`, `298` |
| `totalsegmentator-head-glands-cavities` | `head_glands_cavities` | 3D head CT (HU) | 19 head glands, eyes, lenses, optic nerves, pharynx, palate | `775`, `298` |
| `totalsegmentator-head-muscles` | `head_muscles` | 3D head CT (HU) | 11 masticatory, tongue and digastric muscles | `777`, `298` |
| `totalsegmentator-headneck-bones-vessels` | `headneck_bones_vessels` | 3D head/neck CT (HU) | 12 laryngeal cartilages, hyoid, carotid arteries, jugular veins | `776`, `298` |
| `totalsegmentator-headneck-muscles` | `headneck_muscles` | 3D head/neck CT (HU) | 23 neck, scalene, pharyngeal constrictor and prevertebral muscles | `778`, `779`, `298` |
| `totalsegmentator-oculomotor-muscles` | `oculomotor_muscles` | 3D head CT (HU) | 19 orbital extraocular muscles, eyeballs, optic nerves and skull | `351`, `298` |
| `totalsegmentator-craniofacial-structures` | `craniofacial_structures` | 3D head CT (HU) | Mandible, skull, maxillary and frontal sinuses, dental arches | `115`, `298` |
| `totalsegmentator-abdominal-muscles` | `abdominal_muscles` | 3D trunk CT (HU) | 22 abdominal, paraspinal and thoracic wall muscles | `952`, `300` |
| `totalsegmentator-ventricle-parts` | `ventricle_parts` | 3D head CT (HU) | 12 lateral, third and fourth cerebral ventricle subparts | `552`, `298` |
| `totalsegmentator-hip-implant` | `hip_implant` | 3D pelvic CT (HU) | Hip implant | `260`, `298` |
| `totalsegmentator-breasts` | `breasts` | 3D chest CT (HU) | Breast tissue | `527` |
| `totalsegmentator-vertebrae-body` | `vertebrae_body` | 3D spine CT (HU) | Vertebral bodies and intervertebral discs | `305` |
| `totalsegmentator-teeth` | `teeth` | 3D head CT / CBCT | 77 maxillofacial, individual FDI tooth and dental pulp structures | `113`, `115`, `298` |

```python
from totalsegmentator_mlx.tasks import liver_segments, mr

mri_result = mr.run(image_path="mri.nii.gz", output_dir="mr_out")
liver_result = liver_segments.run(image_path="ct.nii.gz", output_dir="liver_out")
```

### Several CTs

`run` loads each network for its part and releases it before the next one. To
segment several CTs, load the model once; its networks stay loaded until it closes:

```python
from totalsegmentator_mlx import load_model

with load_model() as model:
    for name in ("ct1", "ct2"):
        model.run(image_path=f"{name}.nii.gz", output_dir=name)
```

Set `weights_path` and `precision` (default `"fast-fp32"`) on `load_model`.
Pass the remaining arguments of `run` to `model.run` for each CT. Standard
mode with crops keeps up to eight networks loaded.

For label-only cohorts, `run_batch` keeps one network resident while it processes all
CTs. It stages the CTs and merged labels in temporary files (about 5 bytes per
model-grid voxel). Pass `workspace_dir` to choose the disk.

```python
from totalsegmentator_mlx import run_batch

results = run_batch(image_paths=["ct1.nii.gz", "ct2.nii.gz"], output_dirs=["ct1", "ct2"])
```

### Command line

```bash
totalsegmentator-mlx predict --image-path ct.nii.gz --output-dir out
```

`predict` takes each argument above as a flag with hyphens (`--image-path`, `--output-dir`,
`--weights-path`, `--mode`, `--classes`, `--model-part`, `--roi-subset`, `--robust-crop`,
`--body-seg`, `--force-split`, `--probabilities`, `--overwrite`, `--precision`; each switch also has a
`--no-` form) and prints the run result as JSON.
`totalsegmentator-mlx labels` prints the label IDs.

### Limits

- Supports the `total` CT task (Dataset291–295, 297, 298 and 300 for body cropping) and all
  26 Apache-2.0 MRI and CT subtasks listed above.
- Models use fold 0 without mirroring (`3d_fullres`, `3d_fullres_high`, or `3d_lowres_high`
  for Dataset113). Dataset913 (`lung_nodules`) uses `ResidualEncoderUNet` and also defaults
  to `fast-fp32`.
- Input and output are NIfTI. License-gated TotalSegmentator tasks and upstream's extra
  export, statistics and training options are unsupported.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `totalsegmentator` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.18.0"
medmlx doctor totalsegmentator
medmlx describe totalsegmentator
```

The fast CT model uses a 3 mm grid during inference. Open `outputs/cli-total/mask.nii.gz` on the source CT.

```sh
medmlx run totalsegmentator image_path=ct.nii.gz mode=fast output_dir=outputs/cli-total
```

## License

[Apache-2.0](https://github.com/MedMLX/totalsegmentator-mlx/blob/v0.6.3/LICENSE). See [third-party notices](https://github.com/MedMLX/totalsegmentator-mlx/blob/v0.6.3/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
