# KAN Placement in U-Nets for Medical Image Segmentation

Research implementation for **Accuracy–Efficiency Trade-offs of Kolmogorov–Arnold Network Placement in U-Nets for Medical Image Segmentation**.

**Research lead and repository maintainer:** Muhammad Sunabil Khawaja, School of Information and Communication Engineering, University of Electronic Science and Technology of China. **Contact:** sunabilfaheem6@gmail.com.

The study compares where spline activation layers enter a shared U-Net backbone and whether overlap improvements justify changes in latency, memory and segmentation errors. It includes No-KAN, encoder, bottleneck, decoder, skip, combined and deeper variants, two MLP controls and supplementary operator and architecture comparisons.

## Start here

| Goal | Location |
|---|---|
| Review attribution and citations | [AUTHORS.md](AUTHORS.md), [CITATION.cff](CITATION.cff) |
| Stage datasets | [Dataset preparation](docs/DATASETS.md) |
| Install, train and evaluate | [Reproduction guide](docs/REPRODUCTION.md) |
| Trace manuscript results | [Manuscript evidence mapping](docs/MANUSCRIPT_REPRODUCTION.md) |
| Inspect archived numerical evidence | [Verified results](results/verified_evaluations.json), [Cohort summary](results/cohort_summary.csv) |

Recompute the held-out means and sample standard deviations with the Python standard library:

```sh
python3 analysis/summarize.py
```

The extended campaign contains **153 verified training evaluations**. The original archive contains **98 distinct training records**, and external Kvasir-SEG evaluation covers **36 checkpoints**. These counts represent separate experiments and evaluation populations. As a check, the three ColonFormer seeds on CVC Partition I give **53.50 ± 5.86% IoU** and **64.50 ± 5.56% Dice**. The variations are sample standard deviations in percentage points.

## Source and release status

`models/placement/` contains the placement architecture sources. `additional_research/` contains controlled training, evaluation, profiling, frozen configurations and split metadata. `results/` holds aggregate evidence and checkpoint identities. Raw medical images, ground-truth masks and model weights are obtained separately from authorized sources.

The manuscript is in preparation. Upstream license notices are retained in their respective directories. The original study-specific code is released under the [MIT License](LICENSE). Trained weights are subject to separate distribution terms. See [attribution](AUTHORS.md).

See the [local verification record](docs/VERIFICATION.md) for tested commands and the [release audit](docs/PUBLICATION_AUDIT.md) for publication status.
