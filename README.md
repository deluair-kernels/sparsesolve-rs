# sparsesolve-rs

Pure Rust direct solvers for square sparse real systems. The core uses the standard library only. CSC and CSR inputs require sorted, unique indices. Triplets may be unordered and duplicates are summed. Both triangles of a symmetric matrix must be present and agree exactly.

## Choosing a solver

| CLI | System | Factorization |
| --- | --- | --- |
| `chol` | Positive definite | Left-looking supernodal Cholesky, $PAP^T=LL^T$ |
| `mixed` | Positive definite | Single-precision Cholesky solves with double-precision residuals and corrections to the solution |
| `bk`, `rook` | Symmetric indefinite | Bunch-Kaufman or rook pivoting, $P(A+E)P^T=LDL^T$, with scalar and 2×2 blocks |
| `gp`, `mf` | General | Gilbert-Peierls or multifrontal LU, $PAQ=LU$, with column partial pivoting |

Use `amd` for approximate minimum degree on the symmetric graph, `colamd` for column ordering on the row hypergraph, `nd` for nested dissection by BFS level separators, or `natural` to keep the input order. Defaults are COLAMD for LU and AMD otherwise.

## CLI

Provide `n nnz`, then zero-based `row column value` triples and one length-`n` right-hand side. Whitespace separates fields. This example returns 1 and 2 on separate lines.

```sh
printf '2 4\n0 0 4\n1 0 1\n0 1 1\n1 1 3\n6 7\n' | cargo run --release --bin sparsesolve -- chol amd
```

## Library

Add `sparsesolve-core` from this Git repository or use the local path `crates/sparsesolve-core`.

```rust
use sparsesolve_core::{Csc, Error, Ordering};

fn main() -> Result<(), Error> {
    let a = Csc::new(2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![4., 1., 1., 3.])?;
    let plan = a.analyze(Ordering::Amd).symbolic(&a)?;
    let mut b = [6., 7.];
    plan.factor(&a)?.solve_with_workspace(&mut b, &mut [0.; 2])?;
    assert!((b[0] - 1.).abs() < 1e-12 && (b[1] - 2.).abs() < 1e-12);

    let updated = a.with_values(vec![5., 1., 1., 4.])?;
    let result = plan.mixed(&updated)?.solve(&[7., 9.], 1e-13, 10)?;
    assert!(result.converged);
    Ok(())
}
```

Cholesky reuses the elimination tree, supernodes, scatter map and contributing panels. Mixed refinement solves $A d=b-Ax$ with the low-precision factor and stops when $\|b-Ax\|_\infty \le \text{tol}(\|A\|_\infty\|x\|_\infty+\|b\|_\infty)$ or the correction budget expires. Check `converged`.

For general matrices, call `analysis.lu(&a, LuMethod::GilbertPeierls)` and then `lu.refactor(&updated)`. Replay checks the active column maximum at every pivot and rebuilds on incompatible fill or pivot changes. For KKT matrices, `analysis.ldl(&a, Pivot::Rook, reg)` accepts a static diagonal shift, dynamic pivot floor and optional signs in original variable order. Both perturbations default to zero. Use `diagonal_shifts()` to recover the diagonal of $E$. Inertia refers to the perturbed system.

## Repeated LU solves

[Measured results and raw timings](benchmarks/results.json) on an Apple M5 Max. Each entry is the median time per solve in microseconds. Ratios divide the reference time by Rust time.

| Grid | Unknowns | Rust | Clang -O3 | SciPy | Python | vs C | vs SciPy | vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 1,024 | 15.65 | 25.62 | 33.92 | 1,298.33 | 1.64× | 2.17× | 82.94× |
| 64×64 | 4,096 | 87.61 | 176.34 | 292.95 | 12,795.92 | 2.01× | 3.34× | 146.06× |
| 96×96 | 9,216 | 425.24 | 748.47 | 1,337.01 | 49,746.42 | 1.76× | 3.14× | 116.98× |

The problem is the five-point Dirichlet Laplacian with natural ordering and one RHS. Rust uses packed Gilbert-Peierls factors, C uses independent band elimination followed by CSC substitution, SciPy uses SuperLU, and scalar Python traverses the SuperLU factors. Contiguous fill favors the Rust storage format. Each process warms up twice, then times 11 batches of 32 solves (one solve per batch for scalar Python). Timings include RHS copying or output allocation. They exclude assembly, factorization, process startup and I/O.

The exact grid solution is $x_{ij}=i(s+1-i)j(s+1-j)$ for one-based indices on a side-$s$ grid. The verifier checks every component before summing nearest integers. Floating-point results can differ in their last bits.

## Verification and limits

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python with SciPy. Set `PYTHON` to a suitable interpreter or install uv for automatic dependency resolution. The script checks local-only CI, runs release tests, compares all CLI methods and orderings with SciPy and regenerates the JSON.

Solves are single-threaded. LU and LDLᵀ solve in place without heap allocation. Cholesky accepts caller scratch space. Factorization can allocate as fill grows. LDLᵀ rebuilds its sparse Schur structure. Multifrontal LU uses single-pivot dense fronts that can consume substantial memory. Ordering heuristics can produce different permutations from SuiteSparse. Ill-conditioned systems can lose definiteness in single precision. The timings cover repeated solves on these grids only.
