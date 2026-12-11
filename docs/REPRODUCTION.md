# Reproduction

Run commands from the repository root. A Linux NVIDIA GPU is required for the original controlled training and latency protocol. The archived platform records Python 3.9.18, PyTorch 2.1.0+cu118, CUDA 11.8, cuDNN 8.9.7, OpenCV 4.5.3, Albumentations 1.3.0 and NumPy 1.26.4. The installable requirements use OpenCV 4.5.5.64, so check archived file hashes and distinguish a compatibility run from the original platform.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python additional_research/scripts/test_metrics.py
python additional_research/scripts/campaign.py --architecture-test
```

On a non-CUDA machine install compatible CPU builds of PyTorch and torchvision first. The architecture check uses synthetic images. It does not train or require patient data. ColonFormer additionally needs an isolated compatible MMCV 1.7.2 runtime. This optional stack is separate from the core install.

## Controlled training and evaluation

After staging datasets as described in [DATASETS.md](DATASETS.md), set `KAN_DATA_ROOT` and use a new output path for each run. Repeat with seeds 2981, 1187 and 6147 and the relevant partitions. The frozen YAMLs and registers list valid arms and cohort definitions.

```sh
python additional_research/scripts/campaign.py --verify
python additional_research/scripts/campaign.py --arch NoKAN --partition I --seed 2981 --smoke --out runs/core-smoke
python additional_research/scripts/campaign.py --arch NoKAN --partition I --seed 2981 --out runs/CVC_I_NoKAN_s2981
python additional_research/extension/train_followup.py --config additional_research/configs/FOLLOWUP_BUSI_V2_FROZEN.yaml --arch NoKAN --partition I --seed 2981 --out runs/BUSI_V2_NoKAN_s2981
```

Full runs select a checkpoint using validation mean per-image IoU and then evaluate the held-out split. The evaluation entry points also accept a validation-selected checkpoint with its expected SHA-256 and a new output directory. For example, after the core run completes:

```sh
RUN=runs/CVC_I_NoKAN_s2981
CHECKPOINT=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$RUN/completion.json")
DIGEST=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$RUN/completion.json")
python additional_research/scripts/campaign.py --arch NoKAN --partition I --seed 2981 --checkpoint "$RUN/$CHECKPOINT" --checkpoint-sha256 "$DIGEST" --out runs/CVC_I_NoKAN_s2981_recheck
```

Use the same follow-up configuration when evaluating a follow-up checkpoint. Per-image output includes prediction and reference identifiers, IoU, Dice, surface scores, HD95 where defined and lesion-component counts.

## Computational profiling

`python additional_research/extension/profile_macs.py` counts model arithmetic on 512 × 512 RGB inputs. To measure synchronized RTX 2080 Ti latency and peak memory, use `python additional_research/scripts/profile_current.py --arch NoKAN --checkpoint "$RUN/$CHECKPOINT"`. The reference protocol uses FP32, batch one, 30 warm-ups and 200 synchronized timed passes. Recorded timings and independently counted MACs are available in the results directory. ColonFormer has a convolution/linear subtotal that excludes attention matrix products.

The 400-epoch benchmark inputs and source archive remain with the research team. Earlier placement architecture sources are included. Historical launch environments and checkpoints are separate from the controlled reproduction entry points. A clean GPU rerun is still required to establish end-to-end portability.
