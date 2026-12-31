# Codebase ledger

## Architecture verified 2026-12-30 (America/New_York)

| Path under crates | Responsibility and invariants |
| --- | --- |
| sparsesolve-core/src/lib.rs | Square zero-based CSC, CSR conversion, triplet reduction. Compressed indices strictly increase. Reusable analysis checks the entire pointer and index arrays. |
| sparsesolve-core/src/ordering.rs | Quotient graph degree bounds, dense pruning, subset absorption and recursive graph separators. Permutations map new positions to original indices. |
| sparsesolve-core/src/chol.rs | Tree reach gives the filled column pattern. Adjacent parent columns with matching tails form fundamental supernodes. Left-looking updates use column-major panels. Mixed solves use f32 factors and f64 residuals. |
| sparsesolve-core/src/ldl.rs | Symmetric sparse Schur updates, scaled 2×2 pivots, signed regularization. Shifts and solutions use original coordinates. |
| sparsesolve-core/src/lu.rs | DFS reach or row-element fronts with partial pivoting. Contiguous column spans omit row indices. Numeric replay falls back on missing structure or pivot changes. |
| sparsesolve-cli/src/bin | sparsesolve reads coordinate systems from stdin. kernel times warmed solves in process. |

## Verification receipt, 2026-12-30 local

- `scripts/verify.sh` exited 0 with an explicit Python interpreter. Formatting and Clippy passed. No hosted workflow or tracked runner artifact.
- Seven release integration tests cover malformed storage, singular and indefinite inputs, CSR pivoting, supernodes, symbolic reuse, mixed refinement, KKT shifts and inertia, remote rook selection, LU replay and changed pivots.
- [SciPy checks](../benchmarks/check.py) passed for six methods across four orderings. The largest absolute residual was below 1.8e-13. The benchmark compared every component with the analytical grid solution and matched all four integer checksums on each grid. [Raw measurements](../benchmarks/results.json) use UTC.
- The README CLI and Rust examples both ran successfully.

## Limits recorded 2026-12-30

Dense fronts and sparse map fill can grow substantially. No parallel factorization, out-of-core storage or automatic equilibration. The benchmarks measure natural-order triangular solves only. General factorization performance and platform-specific parity with vendor libraries remain unverified.
