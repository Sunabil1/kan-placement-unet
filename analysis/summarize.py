"""Summarize verified held-out records without retraining."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parents[1]
d = json.loads((root / "results/verified_evaluations.json").read_text())
assert len(d["runs"]) == 153 and len(d["external"]) == 36
assert not d["issues"] and not d["unfinished"]
cohorts = defaultdict(list)
for r in d["runs"] + d["external"]:
    cohorts[r["campaign"], r["architecture"], r["partition"]].append(r)
print("campaign,architecture,partition,seeds,iou_mean,iou_sd,dice_mean,dice_sd")
for cohort, rows in sorted(cohorts.items()):
    seeds = sorted(int(r["seed"]) for r in rows)
    assert seeds == [1187, 2981, 6147], cohort
    stats = []
    for key in ("iou", "dice"):
        values = [100 * row["overall"][key] for row in rows]
        stats.extend((f"{mean(values):.2f}", f"{stdev(values):.2f}"))
    print(",".join((*cohort, str(len(seeds)), *stats)))
