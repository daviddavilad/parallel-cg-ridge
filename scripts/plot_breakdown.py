import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from parallel_cg_ridge.results import load_results

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--results_dir", type=Path, default=Path("results/final"))
args = parser.parse_args()

strong_files = [args.results_dir / f"strong_scaling_carc_{job}.jsonl" for job in (4321972, 4321973, 4321974)]

weak_files = [args.results_dir / f"weak_scaling_carc_{job}.jsonl" for job in (4328414, 4328415, 4328416)]


def breakdown(paths, strong):
    """Return median per-iteration timing components for each P."""
    jobs = []

    for path in paths:
        rows = load_results([str(path)])
        job = {int(row["P"]): row for row in rows}

        if set(job) != {1, 2, 4, 8, 16, 32}:
            raise ValueError(f"Unexpected MPI rank counts in {path}")

        jobs.append(job)

    ps = sorted(jobs[0])
    compute = []
    communication = []
    other = []

    for p in ps:
        wall_values = []
        compute_shares = []
        comm_shares = []

        for job in jobs:
            row = job[p]

            if not row["converged"]:
                raise ValueError(f"Non-converged solve at P={p}")

            expected_n = 500_000 if strong else 15_625 * p

            if row["n"] != expected_n or row["d"] != 200:
                raise ValueError(f"Unexpected problem size at P={p}")

            # Use paired timings from one rank, not separate maxima
            # that may belong to different ranks.
            comps = np.asarray(row["compute_per_rank"])
            comms = np.asarray(row["comm_per_rank"])

            critical_rank = np.argmax(comps + comms)

            c = comps[critical_rank]
            m = comms[critical_rank]
            wall = row["wall"]
            iters = row["iters"]

            if iters <= 0 or wall <= 0:
                raise ValueError(f"Invalid wall time or iterations at P={p}")

            if c + m > wall * (1 + 1e-10):
                raise ValueError(f"Paired timings exceed wall time at P={p}")

            # Per-iteration wall time in milliseconds.
            wall_values.append(1000 * wall / iters)

            # Fractions preserve the relationship between components.
            compute_shares.append(c / wall)
            comm_shares.append(m / wall)

        # Median over the three independent jobs.
        total = float(np.median(wall_values))
        c = total * float(np.median(compute_shares))
        m = total * float(np.median(comm_shares))
        o = total - c - m

        if o < -1e-10:
            raise ValueError(f"Negative overhead at P={p}: {o}")

        compute.append(c)
        communication.append(m)
        other.append(o)

    return (
        [str(p) for p in ps],
        np.asarray(compute),
        np.asarray(communication),
        np.asarray(other),
    )

strong = breakdown(strong_files, strong=True)
weak = breakdown(weak_files, strong=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

panels = [
    (axes[0], strong, "Strong scaling\nn = 500,000, d = 200 (n/P rows per rank)"),
    (axes[1], weak, "Weak scaling\n15,625 rows per rank, d = 200"),
]

for ax, data, title in panels:
    ps, compute, comm, other = data

    ax.bar(ps, compute, label="Compute (operator)")

    ax.bar(ps, comm, bottom=compute, label="Communication (incl. waiting)")

    ax.bar(ps, other, bottom=compute + comm, label="Other (vector updates, Python)")

    totals = compute + comm + other
    for x, total, m in zip(ps, totals, comm):
        ax.annotate(f"{100 * m / total:.0f}%", (x, total), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)

    ax.set_title(title)
    ax.set_xlabel("MPI ranks (P)")
    ax.set_ylabel("Time per iteration (ms)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(handles, labels, loc="outside lower center", ncol=3)

args.output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(args.output, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved {args.output}")