"""Check solver paths and measure repeated solves on a Dirichlet grid."""

import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release"
RUNS, BATCH = 11, 32


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def poisson(side):
    line = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side))
    return sp.kronsum(line, line, format="csc")


def parity():
    a = poisson(10)
    # Equality-constrained quadratic with one constraint per grid row.
    constraint = sp.kron(sp.eye(10), np.ones((1, 10)))
    kkt = sp.bmat([[a, constraint.T], [constraint, None]], format="csc")
    # Upwind transport term and cyclic equation permutation force row pivoting.
    transport = a + sp.diags([0.75, -0.75], [0, -1], shape=a.shape)
    unsym = transport[np.roll(np.arange(a.shape[0]), 17), :].tocsc()
    cases = [(a, ("chol", "mixed")), (kkt, ("bk", "rook")), (unsym, ("gp", "mf"))]
    errors = {}
    for matrix, methods in cases:
        matrix.eliminate_zeros()
        coo = matrix.tocoo()
        b = np.cos(np.arange(matrix.shape[0]))
        ref = spsolve(matrix, b)
        coords = [f"{r} {c} {v:.17g}" for r, c, v in zip(coo.row, coo.col, coo.data)]
        data = "\n".join([f"{len(b)} {coo.nnz}", *coords, *(map(str, b))])
        for method in methods:
            worst = 0.0
            for order in ("natural", "amd", "colamd", "nd"):
                raw = subprocess.check_output(
                    [BIN / "sparsesolve", method, order], input=data, text=True
                )
                x = np.array(raw.split(), dtype=float)
                np.testing.assert_allclose(x, ref, rtol=1e-10, atol=1e-11, equal_nan=False)
                residual = float(np.max(np.abs(matrix @ x - b)))
                if residual > 1e-10:
                    raise ValueError((method, order, residual))
                worst = max(worst, residual)
            errors[method] = worst
    return errors


def python_kernel(lu, rhs):
    # Convert once, outside the timer. SuperLU has identity permutations here.
    for perm in (lu.perm_c, lu.perm_r):
        np.testing.assert_array_equal(perm, np.arange(rhs.size))

    def columns(matrix):
        m = matrix.tocsc()
        rows, values = m.indices.tolist(), m.data.tolist()
        return [
            [(rows[k], values[k]) for k in range(lo, hi) if rows[k] != j]
            for j, (lo, hi) in enumerate(zip(m.indptr, m.indptr[1:]))
        ]

    lower, upper = columns(lu.L), columns(lu.U)
    diag = lu.U.diagonal().tolist()
    b = rhs.tolist()

    def solve():
        x = b.copy()
        for j, col in enumerate(lower):
            v = x[j]
            for i, a in col:
                x[i] -= a * v
        for j in reversed(range(len(x))):
            v = x[j] = x[j] / diag[j]
            for i, a in upper[j]:
                x[i] -= a * v
        return x

    return solve


def measure(side):
    a = poisson(side)
    t = np.arange(1, side + 1, dtype=np.int64)
    q = t * (side + 1 - t)
    exact = np.outer(q, q).ravel()
    rhs = a @ exact
    lu = splu(a, permc_spec="NATURAL", options={"Equil": False})
    nnz = lu.L.nnz + lu.U.nnz
    timings, errors, checksums = {}, {}, {}

    def record(name, times, x, count):
        if count != nnz or len(times) != RUNS or min(times) <= 0:
            raise ValueError((name, count, nnz, times))
        np.testing.assert_allclose(x, exact, rtol=0, atol=1e-4, equal_nan=False)
        np.testing.assert_array_equal(np.rint(x).astype(np.int64), exact)
        checksums[name] = int(np.rint(x).astype(np.int64).sum())
        errors[name] = float(np.max(np.abs(x - exact)))
        timings[name] = times

    for name, path in (("rust", BIN / "kernel"), ("clang", ROOT / "target/reference")):
        lines = output(path, str(side), str(RUNS), str(BATCH)).splitlines()
        record(name, list(map(int, lines[:RUNS])), np.array(lines[RUNS + 1 :], float),
               int(lines[RUNS]))
    times = []
    for run in range(-2, RUNS):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            x = lu.solve(rhs)
        elapsed = time.perf_counter_ns() - start
        if run >= 0:
            times.append(elapsed)
    record("scipy", times, x, nnz)
    solve = python_kernel(lu, rhs)
    times = []
    for run in range(-2, RUNS):
        start = time.perf_counter_ns()
        values = solve()
        elapsed = time.perf_counter_ns() - start
        if run >= 0:
            times.append(elapsed)
    record("python", times, np.asarray(values), nnz)
    expected = (side * (side + 1) * (side + 2) // 6) ** 2
    if set(checksums.values()) != {expected}:
        raise ValueError(checksums)
    medians = {k: statistics.median(v) / (1 if k == "python" else BATCH) for k, v in timings.items()}
    return {
        "side": side, "n": a.shape[0], "nnz": a.nnz, "factor_nnz": nnz,
        "batch_ns": timings, "median_ns_per_solve": medians,
        "speedup_vs": {k: medians[k] / medians["rust"] for k in ("clang", "scipy", "python")},
        "integer_solution_checksum": checksums, "max_abs_error": errors,
    }


def main():
    results = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin" else platform.processor() or platform.machine(),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "kernel": "natural-order LU solve, five-point Poisson, one RHS, no factorization",
        "runs": RUNS, "batch": {"rust": BATCH, "clang": BATCH, "scipy": BATCH, "python": 1}, "warmup_batches": 2,
        "cli_max_abs_residual": parity(),
        "grids": [measure(side) for side in (32, 64, 96)],
    }
    (ROOT / "benchmarks/results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("CLI parity passed for all methods and orderings.")
    for g in results["grids"]:
        print(g["side"], g["median_ns_per_solve"], g["speedup_vs"])


if __name__ == "__main__":
    main()
