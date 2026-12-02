import numpy as np
from mpi4py import MPI

from parallel_cg_ridge.cg import cg
from parallel_cg_ridge.cg_mpi import (
    assemble_rhs,
    make_distributed_ridge_operator,
    row_partition,
    make_split_ridge_operator,
)
from parallel_cg_ridge.pipelined import pipelined_cg
from parallel_cg_ridge.data import make_ridge_problem
from parallel_cg_ridge.operators import make_ridge_operator


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Same problem generated independently on every rank
n = 500
d = 20
cond = 10.0
lam = 1e-2
seed = 42

X, y, _ = make_ridge_problem(
    n=n,
    d=d,
    cond=cond,
    seed=seed,
)

# Slice this rank's row block
start, stop = row_partition(n, comm)

X_local = X[start:stop]
y_local = y[start:stop]

# Distributed operator and distributed RHS
apply_A_dist, timings = make_distributed_ridge_operator(
    X_local, 
    lam, 
    comm,
)

b_dist = assemble_rhs(
    X_local,
    y_local,
    comm,
)

# Existing serial CG is unchanged
w_dist, iters_dist, res_dist, conv_dist = cg(
    apply_A_dist,
    b_dist,
    tol=1e-10,
    maxiter=100,
)

# Split operator and distributed RHS
start_A, finish_A, split_timings = make_split_ridge_operator(X_local, lam, comm)

def apply_A_split(p):
    req = start_A(p)
    return finish_A(req, p)

w_split, iters_split, res_split, conv_split = cg(
    apply_A_split, b_dist, tol=1e-10, maxiter=100
)

# Pipelined CG
w_pipe, iters_pipe, res_pipe, conv_pipe = pipelined_cg(
    start_A, finish_A, b_dist, tol=1e-10, maxiter=100
)

# Only rank 0 performs the serial reference comparison
if rank == 0:
    apply_A_serial = make_ridge_operator(X, lam)
    b_serial = X.T @ y

    w_serial, iters_serial, res_serial, conv_serial = cg(
        apply_A_serial,
        b_serial,
        tol=1e-10,
        maxiter=100,
    )

    # Verify all four solvers have converged.
    assert conv_dist and conv_serial and conv_split and conv_pipe, (
        f"Convergence failure: dist={conv_dist}, serial={conv_serial}, "
        f"split={conv_split}, pipe={conv_pipe}"
    )

    # Reduction order can shift the CG stopping iteration by one.
    assert abs(iters_dist - iters_serial) <= 1, (
        f"Iteration mismatch: dist={iters_dist}, serial={iters_serial}"
    )

    rel_dist_serial = (
        np.linalg.norm(w_dist - w_serial) / np.linalg.norm(w_serial)
    )
    rel_split_dist = (
        np.linalg.norm(w_split - w_dist) / np.linalg.norm(w_dist)
    )
    rel_pipe_dist = (
        np.linalg.norm(w_pipe - w_dist) / np.linalg.norm(w_dist)
    )

    assert rel_dist_serial < 1e-8, (
        f"Distributed vs serial relative difference: {rel_dist_serial:.3e}"
    )
    assert rel_split_dist < 1e-8, (
        f"Split vs distributed relative difference: {rel_split_dist:.3e}"
    )
    # Pipelined CG has longer recurrences and can accumulate more rounding
    # error; use a looser tolerance than for standard CG.
    assert rel_pipe_dist < 1e-6, (
        f"Pipelined vs distributed relative difference: {rel_pipe_dist:.3e}"
    )

    print(
        f"P={size}: "
        f"iters dist={iters_dist} serial={iters_serial} "
        f"split={iters_split} pipe={iters_pipe} | "
        f"rel diff dist-serial={rel_dist_serial:.1e} "
        f"split-dist={rel_split_dist:.1e} "
        f"pipe-dist={rel_pipe_dist:.1e} | PASS"
    )
