"""Plot CG iterations against kappa(A) for two condition numbers."""

import argparse
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from parallel_cg_ridge.results import load_results

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

runs = [
    ("results/final/lambda_sweep.jsonl", "cond = 1e6"),
    ("results/final/lambda_sweep_none_cond1e4.jsonl", "cond = 1e4"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

for path, label in runs:
    data = sorted(load_results([path]), key=lambda r: r["kappa"])

    kappa = np.array([r["kappa"] for r in data])
    iters = np.array([r["iters"] for r in data])
    lam = np.array([r["lambda"] for r in data])
    d = data[0]["d"]

    # First subplot: iterations vs condition number
    line1, = ax1.plot(kappa, iters, marker="o", label=label)

    # Second subplot: iterations vs regularization parameter
    pos = lam > 0
    line2, = ax2.plot(lam[pos], iters[pos], marker="o", color=line1.get_color(), label=label)

    # Each problem has its own smallest squared singular value.
    sigma2_min = 1.0 / data[0]["cond"]

    exp = int(round(np.log10(data[0]["cond"])))
    ax2.axvline(sigma2_min, color=line2.get_color(), linestyle="-.", linewidth=1.5, label=rf"$\sigma^2_{{\min}} = 10^{{-{exp}}}$")

    # The cond = 1e6 run spans the full condition-number range.
    if label == "cond = 1e6":
        k_ref = iters[0] * np.sqrt(kappa / kappa[0])
        ax1.plot(kappa, k_ref, ":", color="gray", linewidth=1.5, label="√κ reference")

# First subplot
ax1.set_title("Iterations vs. κ(A)")
ax1.set_xscale("log", base=10)
ax1.set_yscale("log", base=10)

ax1.axhline(d, color="gray", linestyle="--", linewidth=1, label="d (exact-arithmetic limit)")

ax1.set_xlabel("Condition number κ(A)")
ax1.set_ylabel("Iterations")
ax1.legend()

# Second subplot
ax2.set_title("Iterations vs. λ")
ax2.set_xscale("log", base=10)
ax2.set_yscale("log", base=10)
ax2.invert_xaxis()

ax2.set_xlabel("Regularization parameter λ")
ax2.set_ylabel("Iterations")
ax2.legend(loc="upper left")

for ax in (ax1, ax2):
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

# Save the figure
output = args.output
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved {output}")