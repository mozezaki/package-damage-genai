# Labeling and provenance

The unit is one RGB view of a cardboard parcel. Assign 1 for an accidental visible breach through the wall, including an irregular tear with an opening. Assign 0 for a continuous wall, even when crushed or dented. Printing, crease shadows and manufactured handles alone do not qualify. Exclude uncertain examples before splitting. After evaluation, retain disputed labels and flag them for future review to avoid changing outcomes.

## Real photographs

The student sorted candidate photos with AI assistance. The retained sources are Apizee (713), BoxCondition v1 (387) and [Package V2 v4](https://universe.roboflow.com/abc-d9ezq/package-v2) (138). The assembly step maps the reviewed pool back to files by digest. One BoxCondition re-encoding was excluded. Source damage categories alone do not establish a puncture. Grouping uses duplicate checks and related views. Unknown crush status stays unknown. The retrospective [error audit](../reports/puncture_v2/ErrorAudit.csv) records possible ambiguity, including raised flaps. There was no independent double-labeling study.

## From-scratch generation

The generator used local FLUX 3 Image Klein Base INT8 ConvRot through ComfyUI. The scene plan varies surface, camera, lighting, tear and deformation. Batch C still requested V shapes in 22 prompts. The later D batch switched to rounded impact descriptions and added chevrons and V shapes to its negative prompt. See [scene templates](../scripts/puncture_v2/flux_plan.py) and [revision](../scripts/puncture_v2/flux300.py).

| Batch | Candidates | Retained | Review evidence | Retained crush labels differing from request |
|---|---:|---:|---|---:|
| Pilot | 20 | 20 | Student decision export | 2 |
| B | 200 | 195 | 182 AI, 18 human | 8 |
| C | 400 | 389 | 374 AI, 26 human | 18 |
| D | 300 | 288 | 271 AI, 29 on hold at initial review | 14 |

The [generation ledger](../reports/puncture_v2/generation.csv) records requested and retained labels. The final manifest and sorted folders determine inclusion. Of the 29 D candidates marked hold, 17 appear in the final cohort and 12 were excluded. The records do not identify who resolved each held item. No human attribution is inferred. All 892 retained hole labels matched the requests. Crush status differed for 42 images. For example, F01 was requested as crushed with a hole but retained as a hole without crushing. C226 was excluded because the slot resembled a handle. High retention does not establish accuracy on real photos.

## Separate render study

The [Parcel3D dataset](https://www.kaggle.com/datasets/ayesha19765/parcel3d) supplied original renders. AI visual review before consulting scores accepted 229 pairs, rejected nine and withheld twelve. P031 shows a plausible split, P008 may affect only a label and P143 loses printed artwork. Whole pairs were kept together. Of the accepted pairs, 130 went to training, 72 to evaluation and 27 were set aside for separation of base models and textures. [Review decisions](../reports/puncture_v2/pair_review.csv) and [split](../reports/puncture_v2/transfer_split.csv) document the selection. All render images stayed outside the original 2,130-image study.
