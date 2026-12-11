# Datasets

Obtain CVC-ClinicDB, BUSI, GlaS and Kvasir-SEG from their original providers under their applicable terms. Do not use an ad hoc split to reproduce the reported results.

Set `KAN_DATA_ROOT` to a directory containing an `inputs/` subdirectory:

| Cohort | Expected layout | Manifest |
|---|---|---|
| CVC-ClinicDB | `inputs/cvc/images/{id}.png` and `inputs/cvc/masks/{id}.png` | `M1_CVC_FROZEN_SPLIT.csv`, `cvc_split_20261129.csv`, `cvc_split_20261130.csv` |
| BUSI V2 | `inputs/busi_temp/Dataset_BUSI_with_GT/{category}/`, original filenames | `BUSI_V2_FROZEN.csv` |
| GlaS | `inputs/glas/{images,masks}/{train,val,test}/{id}.png` | `M1_GLAS_OFFICIAL_SPLIT.csv` |
| Kvasir-SEG | Original ZIP and authorized local inventory | External evaluator and archived results |

The manifests are under `additional_research/manifests/`. Compare the CVC image and mask bytes to the supplied SHA-256 inventory using `python additional_research/scripts/campaign.py --verify`. The input inventory uses repository-relative paths for portability. Exact PNG conversion and file names matter. GlaS requires one image and one mask per image ID across the local split subdirectories. The BUSI loader merges multiple masks by union. CVC partitions use mapped acquisition groups and do not establish patient independence.

Kvasir-SEG stored results can be summarized without the dataset. Repeating inference additionally requires the original ZIP, the frozen external inventory and the specified validation-selected source checkpoints.
