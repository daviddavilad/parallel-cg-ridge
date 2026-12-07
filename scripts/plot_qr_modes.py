"""Compare total speedup and preconditioner time for three QR modes."""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from parallel_cg_ridge.results import load_results

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

files = [f"results/final/precond_shared_r_carc_436146{job}.jsonl" for job in (7, 8, 9)]

rows = load_results(files)

# Group measurements by QR mode and MPI rank count.
groups = {}

for r in rows:
    key = (r["qr_mode"], r["P"])
    groups.setdefault(key, []).append(r)

modes = {
    "replicated": "replicated QR, private R",
    "root": "root QR, private R",
    "shared": "root QR, shared R per node",
}

ps = [1, 2, 4, 8, 16, 32]

# Verify the expected three jobs per configuration.
for mode in modes:
    for p in ps:
        group = groups.get((mode, p), [])

        if len(group) != 3:
            raise ValueError(
                f"Expected 3 results for mode={mode}, P={p}; "
                f"found {len(group)}"
            )

        if not all(r["converged"] for r in group):
            raise ValueError(f"Non-converged solve for mode={mode}, P={p}")

        if not all(r["n"] == 50_000 and r["d"] == 500 and r["s"] == 1000 and r["zeta"] == 1 and r["lam"] == 0 for r in group):
            raise ValueError(f"Unexpected problem configuration: mode={mode}, P={p}")

# Common baseline for ALL modes.
baseline = np.median([r["total_wall"] for r in groups[("replicated", 1)]])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

for mode, label in modes.items():
    total_times = []
    precond_times = []

    for p in ps:
        group = groups[(mode, p)]

        # Median total runtime across the three jobs.
        total = np.median([r["total_wall"] for r in group])

        # Preconditioner application time per iteration, in ms.
        precond = np.median([1000 * r["precond_time"] / r["iters"] for r in group])

        total_times.append(total)
        precond_times.append(precond)

    total_times = np.asarray(total_times)
    precond_times = np.asarray(precond_times)

    speedup = baseline / total_times

    # Left: speedup relative to the same P=1 baseline.
    line, = ax1.plot(ps, speedup, marker="o", linewidth=2, label=label)

    # Right: reuse the same color for the same mode.
    ax2.plot(ps, precond_times, marker="o", linewidth=2, color=line.get_color(), label=label)

# Left panel: log2 x-axis, linear y-axis.
ax1.set_title("Total-time speedup")
ax1.set_xscale("log", base=2)
ax1.set_xticks(ps)
ax1.set_xticklabels([str(p) for p in ps])
ax1.set_ylim(bottom=0)

ax1.set_xlabel("MPI ranks (P)")
ax1.set_ylabel("Speedup relative to replicated QR, P=1")

# Right panel: linear axes.
ax2.set_title("Preconditioner application cost")
ax2.set_xscale("log", base=2)
ax2.set_xticks(ps)
ax2.set_xticklabels([str(p) for p in ps])
ax2.set_ylim(bottom=0)

ax2.set_xlabel("MPI ranks (P)")
ax2.set_ylabel("Apply M⁻¹ time per iteration (ms)")

for ax in (ax1, ax2):
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

ax1.legend(loc="upper left")

fig.suptitle("n = 50,000, d = 500, s = 2d, ζ = 1, λ = 0. Hopper, one node, medians of 3 jobs", fontsize=12)

# Save the figure.
output = args.output
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved {output}")