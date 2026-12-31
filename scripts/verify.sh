#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if compgen -G '.github/workflows/*.yml' >/dev/null || compgen -G '.github/workflows/*.yaml' >/dev/null; then
    echo "Hosted workflows are forbidden" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/.*|__pycache__/.*)$'; then
    echo "Tracked runner or build artifacts" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --release
cargo build --release --workspace
clang -std=c11 -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ -n "${PYTHON:-}" ]]; then
    "$PYTHON" benchmarks/check.py
elif python3 -c 'import scipy.sparse.linalg' 2>/dev/null; then
    python3 benchmarks/check.py
else
    uv run --with scipy python benchmarks/check.py
fi
