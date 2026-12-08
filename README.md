# Parallel Matrix-Free Conjugate Gradient for Large-Scale Ridge Regression

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![MPI](https://img.shields.io/badge/MPI-mpi4py%20%2B%20Open%20MPI-informational)

A matrix-free, distributed-memory conjugate gradient (CG) solver for ridge regression, with strong- and weak-scaling studies on UNM CARC's Hopper cluster, a comparison against pipelined CG, and sketch-based preconditioning.

Final project for MATH 471 (Introduction to Scientific Computing), University of New Mexico, Fall 2026.
**Report:** [`report/report.pdf`](report/report.pdf)

## Research question

As the number of MPI ranks grows, when does the per-iteration global reduction become the limiting cost, and can a communication-hiding variant (pipelined CG) extend strong scaling?

## Findings

- **Communication was never the bottleneck on one node.** One `Allreduce` of $d$ doubles per iteration never exceeded 6% of the time per iteration. Scaling was limited by shared memory bandwidth: weak-scaling efficiency fell to 0.31 at 32 ranks with constant work per rank, and the same 32 ranks ran 35% faster spread over two nodes than packed onto one.
- **Pipelined CG did not help.** It was slower than standard CG in all 54 paired comparisons (median 3.6%). In this layout the inner products need no communication and the only reduction sits inside the operator, so there is little to hide.
- **Iterations follow conditioning, not dimension.** Iterations grow like $\kappa(A)^{0.43}$, and at $\lambda = 0$ CG takes 4,365 iterations on a 500-dimensional problem (finite-precision CG). The plateau at small $\lambda$ tracks $`\sigma^2_{\min}`$, not machine precision.
- **Sparse sketch preconditioning.** A sparse sign sketch with one nonzero per column (CountSketch, $s = 2d$) cuts iterations 77× at $\lambda = 0$, matches a Gaussian sketch to within 0.2% in $\kappa(M^{-1}A)$ over 30 draws, and costs 15× less to set up.
- **Replicated work sets a scaling floor.** In the distributed preconditioner, the QR factorization and triangular solves repeated on every rank nearly doubled in cost at 32 ranks. Factoring once and storing one copy of $R$ per node in MPI shared memory removed the floor and moved the fastest configuration from 16 to 32 ranks.

![Compute vs communication](figures/breakdown.png)

## Method

Ridge regression minimizes $\lVert Xw - y\rVert^2 + \lambda \lVert w\rVert^2$, which leads to the SPD system

$$
(X^\top X + \lambda I)\, w = X^\top y.
$$

- **Matrix-free operator.** $X^\top X$ is never formed. Each iteration applies $Ap = X^\top(Xp) + \lambda p$ at $O(nd)$ cost.
- **Distribution.** $X$ is partitioned by rows and the $d$-vectors are replicated, so the CG inner products are local and the only communication is one `Allreduce` of $d$ doubles per iteration, inside the operator.
- **Pipelined CG.** Ghysels & Vanroose (2014), Algorithm 3, with a non-blocking `Iallreduce`.
- **Sketch-and-precondition.** $M = R^\top R$ from the QR of $[SX;\ \sqrt{\lambda}\, I]$, with a Gaussian sketch (entries $\mathcal{N}(0, 1/s)$) or a sparse sign sketch ($\zeta$ nonzeros per column, each $\pm 1/\sqrt{\zeta}$, in distinct rows).
- **Distributed preconditioner.** $`SX = \sum_r S_r X_r`$ assembled with one reduction. $R$ obtained in one of three modes: replicated (every rank factors), root (rank 0 factors and broadcasts), or shared (one copy per node in an MPI shared-memory window).

## Repository layout

```
src/parallel_cg_ridge/
  data.py          synthetic problems with a prescribed singular spectrum
  operators.py     serial matrix-free ridge operator
  cg.py            CG and preconditioned CG
  cg_mpi.py        row partition, scatter, distributed operators, distributed preconditioner
  pipelined.py     pipelined CG
  precond.py       Gaussian and sparse sign sketch preconditioners
  results.py       loading results, speedup and efficiency
scripts/           benchmark driver, sweeps, correctness checks, CARC job scripts, plotting
tests/             pytest suite
docs/design.md     design decisions, and every prediction and result
docs/derivations/  derivations (normal equations, spectrum, operator, CG, cost model)
results/final/     raw results behind every figure and table (JSON lines)
figures/           figures used in the report
report/            LaTeX source and PDF of the final report
```

## Installation

Requires Python 3.12+ and an MPI implementation (Open MPI).

```bash
sudo apt install libopenmpi-dev openmpi-bin   # or the cluster's MPI module
uv sync
```

## Reproducing the results

**Tests and correctness checks**

```bash
uv run pytest
for p in 1 2 3 4 8; do mpirun -n "$p" uv run python scripts/check_mpi.py; done          # distributed CG vs serial
for p in 1 2 3 4;   do mpirun -n "$p" uv run python scripts/check_dist_precond.py; done          # distributed preconditioner vs serial
```

**A single benchmark run**

```bash
mpirun -n 4 uv run python scripts/benchmark.py --n 100000 --d 200
mpirun -n 4 uv run python scripts/benchmark.py --n 50000 --d 500 --cond 1e6 --lam 0 \
    --precond sparse --s_factor 2 --zeta 1 --qr shared
```

`benchmark.py` pins one BLAS thread per rank and pins each rank to a core. It prints one JSON line with per-rank compute and communication times.

**Serial sweeps** (regularization, conditioning, preconditioning)

```bash
uv run python scripts/lambda_sweep.py --precond none                                   # cond = 1e6
uv run python scripts/lambda_sweep.py --precond none --cond 1e4
uv run python scripts/lambda_sweep.py --precond gaussian --s_factor 2                  # and --s_factor 4
uv run python scripts/lambda_sweep.py --precond sparse --s_factor 2 --zeta 1           # and --zeta 2, 4
uv run python scripts/sketch_quality.py                                                # 30 sketch draws per arm
```

**Scaling studies on CARC** (Slurm, run from the repository root on Hopper)

| study | job script |
|---|---|
| strong scaling, one node | `scripts/strong_scaling_carc.sh` |
| strong scaling, several sizes | `scripts/crossover_sweep.sh` |
| strong scaling, two nodes | `scripts/strong_scaling_carc_multinode.sh` |
| weak scaling | `scripts/weak_scaling_carc.sh` |
| standard vs pipelined CG | `scripts/pipelined_comparison.sh` |
| distributed preconditioner, replicated QR | `scripts/precond_scaling_carc.sh` |
| replicated vs root QR, $d = 300$ cache test | `scripts/precond_qr_mode_carc.sh` |
| replicated vs root vs shared $R$ | `scripts/precond_shared_r_carc.sh` |

```bash
sbatch scripts/strong_scaling_carc.sh
```

**Figures** (from the data in `results/final/`)

```bash
uv run python scripts/plot_breakdown.py --output figures/breakdown.png
uv run python scripts/plot_lambda.py --output figures/lambda_sweep_comparison.png
uv run python scripts/plot_qr_modes.py --output figures/qr_modes_comparison.png
uv run python scripts/plot_scaling.py speedup results/final/strong_scaling_carc_4322304.jsonl
uv run python scripts/plot_precond.py results/final/lambda_sweep_none_s1.jsonl \
    results/final/lambda_sweep_gaussian_s2.jsonl results/final/lambda_sweep_sparse_s2_z{1,2,4}.jsonl
```

## Tech stack

| Component | Choice |
|---|---|
| Language | Python 3.12+ |
| Libraries | NumPy, SciPy (sparse sketches, triangular solves) |
| Parallelism | mpi4py over Open MPI |
| Environment | uv |
| Testing | pytest |
| Cluster | UNM CARC (Hopper) |

## References

- M. R. Hestenes and E. Stiefel (1952), *Methods of conjugate gradients for solving linear systems*.
- Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed.
- A. Greenbaum (1989), *Behavior of slightly perturbed Lanczos and conjugate-gradient recurrences*.
- P. Ghysels and W. Vanroose (2014), *Hiding global synchronization latency in the preconditioned conjugate gradient algorithm*.
- S. Cools, J. Cornelis and W. Vanroose (2019), *Numerically stable recurrence relations for the communication hiding pipelined conjugate gradient method*.
- V. Rokhlin and M. Tygert (2008), *A fast randomized algorithm for overdetermined linear least-squares regression*.
- X. Meng, M. A. Saunders and M. W. Mahoney (2014), *LSRN: A parallel iterative solver for strongly over- or underdetermined systems*.
- K. L. Clarkson and D. P. Woodruff (2017), *Low-rank approximation and regression in input sparsity time*.

## Acknowledgments

Computations were performed on UNM's Center for Advanced Research Computing (CARC) Hopper cluster.