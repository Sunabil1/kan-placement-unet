# Manuscript evidence mapping

| Result | Evidence here | Reproduction |
|---|---|---|
| Controlled run counts | `results/verified_evaluations.json`, frozen registers | Count completed cohorts and external checkpoint rows separately |
| Controlled partition, modality, external and sensitivity overlap | Same snapshot | `python analysis/summarize.py` |
| Timing/parameter/memory columns | Snapshot profile rows | Repeat inference using the exact hardware protocol in the reproduction guide |
| Counted MACs | `results/counted_macs.csv` | `python additional_research/extension/profile_macs.py` |
| ColonFormer seed statistics | Snapshot ColonFormer records for Partition I | `python analysis/summarize.py` |
| Historical and supplemental visual evidence | Original research archive | Source images and masks require their own release clearance |

The current repository reproduces aggregates from archived evidence. Full manuscript figure regeneration and the Version 2D resource-selection and stability analyses are outside the verified commands in this staging copy.
