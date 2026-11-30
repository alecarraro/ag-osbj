# AG-OSBJ

A high-performance, double-precision SVD solver for NVIDIA Hopper GPUs.

AG-OSBJ (Affine-Geometry One-Sided Block Jacobi) is a header-only CUDA library for computing the full singular value decomposition $A = U\Sigma V^\top$ of dense square matrices. It implements a one-sided block Jacobi method using FP64 Tensor Cores, combining high performance with high relative accuracy.

The underlying algorithm is described in:

> Alessandro Carraro and Francesco Tudisco,  
> *Parallel Block Jacobi SVD with Variable Column Partitioning*, 2026.  
> [arXiv:2611.37581](https://arxiv.org/abs/2611.37581)

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/timing-dark.svg">
  <img alt="Full SVD runtime of AG-OSBJ and cuSOLVER on an NVIDIA H200 NVL" src="docs/timing-light.svg">
</picture>

Full SVD benchmark on an NVIDIA H200 NVL (CUDA 12.9), across 13 test matrices from eight spectral families, with condition numbers up to $10^{10}$. Solid lines show median runtimes; shaded regions show the interquartile range.

For matrix sizes from 512 to 8192:

| cuSOLVER routine | Median speedup across matrix sizes |
|---|---:|
| `gesvd` | 5–9× |
| `gesvdj` | 5–8× |
| `gesvdp` | 1.6–2.3× up to $n = 2048$ |

AG-OSBJ outperforms `gesvd` in 114 of 117 benchmark cases and `gesvdj` in all 117.

As with other Jacobi methods, runtime depends on the singular value distribution. At $n = 16384$, matrices requiring only two sweeps are decomposed in approximately 1.3 seconds, compared with roughly 8 seconds for `gesvdp`. For more demanding spectra, `gesvdp` is generally faster.

## Numerical accuracy

An important advantage of one-sided Jacobi methods is their ability to resolve small singular values to high relative accuracy. AG-OSBJ retains this property for column-graded matrices of the form $A = BD$, where $B$ is well conditioned and $D$ is diagonal, even when the scaling in $D$ is severe.

The following table reports the maximum relative singular value error against LAPACK's `DGEJSV`, over two random graded matrix families and sizes from 512 to 8192.

| Solver | $\kappa(D) = 10^4$ | $\kappa(D) = 10^{10}$ |
|---|---:|---:|
| **AG-OSBJ** | **1.5e−13** | **8.0e−14** |
| cuSOLVER `gesvdj` | 5.9e−12 | 2.9e−8 |
| cuSOLVER `gesvd` | 2.4e−13 | 2.0e−7 |
| cuSOLVER `gesvdp` | 5.9e−13 | 2.4e−6 |

Across the 13 benchmark matrices, the dimension-normalized
reconstruction and orthogonality errors satisfy:

- Backward error: $\tfrac{\|A-U\Sigma V^\top\|_F}{n\|A\|_F} \leq 1.3\times10^{-17}$.
- Left orthogonality error: $\tfrac{\|I-U^\top U\|_F}{n} \leq 1.1\times10^{-14}$.
- Right orthogonality error: $\tfrac{\|I-V^\top V\|_F}{n} \leq 5.9\times10^{-16}$.

## Supported configurations

| | |
|---|---|
| Hardware | NVIDIA Hopper (`sm_90`), H100 / H200 |
| Precision | FP64 |
| Matrix dimensions | Square, $n > 64$ |
| Storage | Column-major, device memory |
| Decomposition | Full SVD |
| Dependencies | CUDA ≥ 12.6, C++20, CUTLASS ≥ 4.2 |

The solver has been tested on the NVIDIA H200 NVL.

Singular values are returned unsorted, and the solver processes one matrix per call. For tall matrices, a preliminary QR factorization reduces the problem to the SVD of the triangular factor $R$.

For rank-deficient inputs, columns of $U$ corresponding to zero singular values are returned as zero vectors rather than an orthonormal completion.

## Usage

The library is header-only. As with cuSOLVER, you query the workspace size and
then call the solver:

```cpp
#include <jacobi/one_sided_jacobi.cuh>

// d_a: the n x n matrix A, column-major on the device, leading dimension lda.
// It is overwritten with U diag(sigma). lda and ldv must be even.
jacobi::Options options;                       // the defaults:
options.max_sweeps = 100;                      // sweeps before giving up
options.panel_width = 0;                       // 64 or 128; 0: 64 below n = 3072, else 128
options.ordering = jacobi::Ordering::affine;   // or jacobi::Ordering::block_round_robin
options.stream = nullptr;                      // the CUDA stream to run on

// The workspace depends on the options: query it with the same ones.
void* d_work = nullptr;
cudaMalloc(&d_work, jacobi::one_sided_jacobi_workspace_bytes(n, options));

int sweeps = jacobi::one_sided_jacobi(d_a, lda, n,
                                      d_u, ldu,   // U, n x n
                                      d_sigma,    // the n singular values
                                      d_v, ldv,   // V, n x n
                                      d_work, options);
if (sweeps < 0) {
    // not converged within options.max_sweeps
}
cudaFree(d_work);
```

The call returns once the SVD is in `d_u`, `d_sigma` and `d_v`, with the number
of sweeps it took. It stops when every pair of columns has a cosine below
$n\epsilon$.

## Building

You need an NVIDIA Hopper GPU, CUDA 12.6 or newer, a C++20 host compiler, and
the headers of [CUTLASS](https://github.com/NVIDIA/cutlass) 4.2 or newer. To
build and run the tests, you also need CMake 3.20 or newer:

```sh
git clone https://github.com/alecarraro/ag-osbj.git
cd ag-osbj
git clone --depth 1 --branch v4.2.1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -DJACOBI_BUILD_CUDA=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The build takes about a minute and a half, and the tests about 15 seconds on an
H200. The CUDA tests skip on GPUs other than `sm_90`; with CUTLASS
elsewhere, pass `-DJACOBI_CUTLASS_INCLUDE_DIR=/path/to/cutlass/include`.

To use the solver in your own code, add the two include directories and compile
for `sm_90` with C++20:

```sh
nvcc -std=c++20 -O3 -arch=sm_90 --expt-relaxed-constexpr \
    -I ag-osbj/include -I ag-osbj/third_party/cutlass/include my_svd.cu -o my_svd
```

## Citation

```bibtex
@misc{carraro2026variable,
  title         = {Parallel Block {J}acobi {SVD} with Variable Column Partitioning},
  author        = {Carraro, Alessandro and Tudisco, Francesco},
  year          = {2026},
  eprint        = {2611.37581},
  archivePrefix = {arXiv}
}
```

## License

BSD 3-Clause, see [LICENSE](LICENSE). CUTLASS, which you clone separately, is
also BSD 3-Clause.
