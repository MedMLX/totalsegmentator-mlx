# Third-party notices

MedMLX-authored additions are licensed under [Apache-2.0](LICENSE).
The upstream attribution and license notices are retained below.

totalsegmentator-mlx extracts the existing MedMLX integration and the
TotalSegmentator v2 CT outer pipeline into a native model package.

TotalSegmentator source and label tables:
  https://github.com/wasserth/TotalSegmentator
  Apache License, Version 2.0 (included as LICENSE).
  Original creators: Jakob Wasserthal, Tugba Akinci D'Antonoli and colleagues
  (University Hospital Basel).

The extracted CT and MRI paths preserve canonical orientation, resampling,
ordered multi-part global label merging, crop localization, nearest-neighbor
label restoration and the NIfTI label table for all 27 Apache-2.0 tasks (`total`,
`total_mr`, `body`, `body_mr`, `lung_vessels`, `lung_nodules`, `liver_segments`,
`liver_segments_mr`, `liver_lesions`, `liver_lesions_mr`, `cerebral_bleed`,
`pleural_pericard_effusion`, `vertebrae_mr`, `kidney_cysts`, `trunk_cavities`,
`head_glands_cavities`, `head_muscles`, `headneck_bones_vessels`,
`headneck_muscles`, `oculomotor_muscles`, `craniofacial_structures`,
`abdominal_muscles`, `ventricle_parts`, `hip_implant`, `breasts`,
`vertebrae_body`, `teeth`). Licensed/commercial upstream tasks and non-MLX
backends are not included.

Upstream subtask citations and credits:
- TotalSegmentator CT: https://doi.org/10.1148/ryai.230024
- TotalSegmentator MRI: https://doi.org/10.1148/radiol.241613
- Lung vessels and airways: https://www.nature.com/articles/s41597-025-06074-6
  and Skeleton Recall Loss https://arxiv.org/abs/2404.03010
- Lung nodules (Dataset913): provided by BLUEMIND AI (Fitzjalen R., Aladin M., Nanyan G.)
- Couinaud liver segments: https://doi.org/10.1007/978-3-030-32692-0_32
- Cerebral bleed: https://doi.org/10.3390/jcm12072631
- Pleural and pericardial effusion: https://doi.org/10.1097/RLI.0000000000000869
  and https://doi.org/10.3390/diagnostics12051045
- Liver lesions (CT/MRI): https://doi.org/10.1007/s10278-025-01716-y
- Head and neck glands, cavities, bones, vessels and muscles: https://www.mdpi.com/2072-6694/16/2/415
- Craniofacial structures: https://www.ijoms.com/article/S0901-5027(25)01499-7/fulltext
- Abdominal and thoracic wall muscles: https://doi.org/10.1101/2025.01.13.25319967
- Teeth (Dataset113, ToothFairy3): https://openaccess.thecvf.com/content/CVPR2025/html/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.html
- Hip implant training dataset: https://doi.org/10.5281/zenodo.20272030

The MedMLX adapter is by Joseph Sandoval and Alfredo Sandoval Jr., under the
Apache License, Version 2.0.

nnunet-mlx is a separate dependency and retains its own Apache-2.0 and MIT
notices. Model checkpoint terms are separate from these source-code licenses.

Dependencies declared in [pyproject.toml](pyproject.toml) are installed separately
and retain their respective licenses.

## Example images

`docs/autopet.png` shows CT and model-derived surfaces from
[autoPET-III-Lite](https://huggingface.co/datasets/YongchengYAO/autoPET-III-Lite),
licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The [PyPI 0.4.2 description](https://pypi.org/project/totalsegmentator-mlx/0.4.2/)
links to `docs/example.png`. Its surfaces use the same autoPET source. The axial
slice comes from [AMOS22](https://zenodo.org/records/7262581) by Yuanfeng Ji
and colleagues, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
