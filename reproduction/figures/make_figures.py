"""New plotting helper for archived or regenerated headline results, not original paper figure source."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--timing", type=Path, default=Path("reference_results/exp21_timing.csv"))
p.add_argument("--summary", type=Path, default=Path("reference_results/exp22_summary.csv"))
p.add_argument("--outdir", type=Path, default=Path("figures/generated"))
a = p.parse_args()
a.outdir.mkdir(parents=True, exist_ok=True)
with a.timing.open() as f:
    timing = {r["policy"]: float(r["median_ms"]) for r in csv.DictReader(f) if r["workload"] == "16x512"}
with a.summary.open() as f:
    failures = {r["policy"]: int(r["policy_failures"]) for r in csv.DictReader(f) if r["location"] == "both"}
for values, keys, ylabel, name in [
    (timing, ["FP32","AMP","EXTENDED_B1_B6"], "Median latency (ms)", "latency"),
    (failures, ["AMP","EXTENDED_B1_B6"], "Non-finite cases", "holdout_failures"),
]:
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(["Proposed" if k == "EXTENDED_B1_B6" else k for k in keys], [values[k] for k in keys])
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(a.outdir / (name + ".png"), dpi=300)
    plt.close(fig)
