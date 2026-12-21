# Rust/Rayon benchmark

Rust is the default backend for repeated Day99 search where possible. The library uses Rayon for independent prediction vectors and chunks of comparable survival pairs, and is exposed by ctypes. Harrell C-index uses a Fenwick tree with exact censoring/time/risk ties in O(n log n) per vector. The pairwise logistic loss computes its value and gradient in one pass per chunk. A NumPy/scikit-learn/SciPy fallback remains necessary for model fitting and the no-install Kaggle notebook.

```bash
cargo test --release --locked
cargo build --release --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RAYON_NUM_THREADS=9 python perf_native.py --workers 9
RAYON_NUM_THREADS=2 python perf_native.py --workers 2
RAYON_NUM_THREADS=1 python actions_compare.py --data /private/competition/data --workers 9 --repeats 1
```

With a multiprocessing pool, use one Rayon thread per worker to avoid oversubscription. With a single process use the available CPU count. Do not fork after initializing Rayon. The synthetic performance test uses fixed inputs (1146 observations, 32 score vectors), checks all metric results exactly to floating-point tolerance, and verifies logistic loss and gradient against NumPy/SciPy including extreme values. Speedups compare the same mathematical workload, not identical algorithms. The Rust metric improves algorithmic complexity over Python/C quadratic pair counting. Compare both individual kernels and full repeated-model search.

The Actions workflow uses 2 workers and 2 Rayon threads in the microbenchmark. The optional competition test reads the existing repository secret only in the authenticated download step, checks archive paths, uses a protected temporary directory, and reports aggregate timing and numerical agreement only. No competition files, model weights, predictions or credentials are committed, cached, or uploaded. No Kaggle submission is made. The workflow is scoped to the codex branch only.
