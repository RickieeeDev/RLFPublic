// rlf CUDA kernels. All arithmetic is f32.
//
// Long sums use the same scheme as the CPU code (rlf_common::fsum): at most KC products are
// accumulated in plain f32 (fused multiply-add, one rounding each), then folded into a
// double-word (hi + lo) accumulator with error-free two_sum steps. Plain adds and multiplies
// that must not be contracted or reordered use the explicit _rn intrinsics.

#include <stdint.h>
#include <cuda_pipeline.h>

#define BM 128
#define BK 16
#define TM 8
#define THREADS 256
#define KC 128
#define PAD 4

// ---- double-word helpers ----

__device__ __forceinline__ void two_sum(float a, float b, float &s, float &e) {
    s = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

// (hi, lo) += x, renormalized so |lo| stays below half an ulp of hi
__device__ __forceinline__ void dw_add(float &hi, float &lo, float x) {
    float s, e;
    two_sum(hi, x, s, e);
    two_sum(s, __fadd_rn(e, lo), hi, lo);
}

// (hi, lo) += (h2, l2)
__device__ __forceinline__ void dw_add_dw(float &hi, float &lo, float h2, float l2) {
    float s, e;
    two_sum(hi, h2, s, e);
    two_sum(s, __fadd_rn(e, __fadd_rn(lo, l2)), hi, lo);
}

// Activation codes match rlf_nn::Activation: 0 identity, 1 relu, 2 leaky relu(p), 3 tanh
__device__ __forceinline__ float act_fwd(int code, float p, float x) {
    switch (code) {
        case 1: return fmaxf(x, 0.0f);
        case 2: return x < 0.0f ? __fmul_rn(x, p) : x;
        case 3: return tanhf(x);
        default: return x;
    }
}

// ---- GEMM ----
//
// Summation (each output's k products in order): two-level blocked f32 sums. kc products are
// accumulated with fused multiply-adds, then each chunk sum is added to the running sum `hi`.
// With a block's k range split into n_c chunks, the worst-case error is (kc + n_c - 2) roundings
// of sum |a * b|; the host picks kc ~ sqrt(block k) and keeps block k <= 4096, so that is at most
// 126 roundings (62 at k = 1024): never worse than folding 128-product chunks into a double word,
// and with one register per output instead of two (these kernels are register-bound).
// A k slice's sum is a plain f32 (no low word), so k-split partials are single floats; gemm_reduce
// combines them in double words.
//
// C (M x N) = A' (M x K) . B' (K x N), where
//   AT = false: A stored M x K (row-major), AT = true: A stored K x M
//   BT = false: B stored N x K,             BT = true: B stored K x N
// Block tile BM x BNW; each thread computes TM x TNT outputs (TNT = 4: 64 columns with 256 threads or
// 128 with 512; TNT = 8: 128 columns with 256 threads). A thread's columns come in groups of 4,
// spaced BNW * 4 / TNT apart, so the B reads of a warp stay contiguous (no bank conflicts). Grid: (ceil(N / BNW), ceil(M / BM), splits); z slice covers k in
// [z * k_chunk, ...). With part != null the slice writes its partial sums there (layout [z][M][N]);
// otherwise it finishes the output:
//   v = act(acc + bias[col] + (accumulate ? old C : 0))
//   if gy:     v *= act'(gy) for activation `gact` (from its output gy: the backward pass, fused;
//              same operations as the act_backward kernel, so bit-identical to running it after)
//   if cs_hi:  per block, the column sums of v over the block's rows go to cs_hi/cs_lo[blockIdx.y][col]
//              (double-word; col_sums_final adds the row blocks up: the bias gradient, fused)
//   if axpy:   C = fma(alpha, v, old C), the same single rounding as the axpy kernel after it
// Zero skips (exact: a product with an exact zero factor leaves every running sum unchanged, since
// none of them is ever -0): with nz_k, the k tiles whose 16 positions hold only zeros in A are not
// multiplied; with nz_n, blocks whose columns of B hold only zeros skip the whole k loop. Bit g of
// these masks (u32 words) is set when positions [16g, 16g + 16) hold any nonzero value.

// g *= f'(z), from the activation output y (identical to the act_backward kernel)
__device__ __forceinline__ float act_grad(int code, float p, float y, float g) {
    switch (code) {
        case 1: return y <= 0.0f ? 0.0f : g;
        case 2: return y < 0.0f ? __fmul_rn(g, p) : g;
        case 3: return __fmul_rn(g, __fmul_rn(__fsub_rn(1.0f, y), __fadd_rn(1.0f, y)));
        default: return g;
    }
}

// Final step of a GEMM block: either the partial sums of a k slice, or the finished output (bias,
// accumulate, activation, fused derivative) and the fused column sums. `scratch`: at least
// 2 * (BM / TM) * BNW floats of shared memory that no thread reads any more.
template <int BNW, int TNT, typename ColOf>
__device__ __forceinline__ void gemm_finish(int M, int N, float *__restrict__ C, const float *__restrict__ bias, int accumulate, int act, float act_p,
                                            float *__restrict__ part, const float *__restrict__ gy, int gact, float gact_p,
                                            float *__restrict__ cs_hi, float *__restrict__ cs_lo, int axpy, float alpha, float (&hi)[TM][TNT], float (&lo)[TM][TNT],
                                            float *scratch, int tid, int tx, int ty, int row0, int col0, ColOf col_of) {
    if (part) {
        // The slice's sum is exactly hi (its low word is zero)
#pragma unroll
        for (int i = 0; i < TM; i++) {
            int r = row0 + ty * TM + i;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < TNT; j++) {
                int c = col0 + col_of(j);
                if (c >= N) continue;
                part[(size_t)blockIdx.z * M * N + (size_t)r * N + c] = hi[i][j];
            }
        }
        return;
    }

    // Finish: bias, accumulate, activation, fused derivative; column sums of the finished values
    float csh[TNT], csl[TNT];
#pragma unroll
    for (int j = 0; j < TNT; j++) csh[j] = csl[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < TM; i++) {
        int r = row0 + ty * TM + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < TNT; j++) {
            int c = col0 + col_of(j);
            if (c >= N) continue;
            size_t o = (size_t)r * N + c;
            float h = hi[i][j], l = lo[i][j];
            if (bias) dw_add(h, l, bias[c]);
            if (accumulate) dw_add(h, l, C[o]);
            float v = act_fwd(act, act_p, __fadd_rn(h, l));
            if (gy) v = act_grad(gact, gact_p, gy[o], v);
            if (axpy) v = fmaf(alpha, v, C[o]);
            C[o] = v;
            dw_add(csh[j], csl[j], v);
        }
    }
    if (cs_hi) {
        // Reduce the per-thread column sums over the BM / TM thread rows
        constexpr int ROWS = BM / TM;
        float *sh = scratch;
        float *sl = sh + ROWS * BNW;
#pragma unroll
        for (int j = 0; j < TNT; j++) {
            sh[ty * BNW + col_of(j)] = csh[j];
            sl[ty * BNW + col_of(j)] = csl[j];
        }
        __syncthreads();
        if (tid < BNW && col0 + tid < N) {
            float h = 0.0f, l = 0.0f;
            for (int y = 0; y < ROWS; y++) dw_add_dw(h, l, sh[y * BNW + tid], sl[y * BNW + tid]);
            cs_hi[(size_t)blockIdx.y * N + col0 + tid] = h;
            cs_lo[(size_t)blockIdx.y * N + col0 + tid] = l;
        }
    }
}

// EXTRA: compile in the zero skips and the axpy finish (only the _z kernels: the extra branches cost
// the register-bound main kernels 3-8% even when unused)
// ASYNC_TN: Tn operands copied straight into shared memory
template <bool AT, bool BT, int BNW, int NT, int TNT, bool EXTRA = false, bool ASYNC_TN = false>
__device__ __forceinline__ void gemm_body(int M, int N, int K, const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
                                          const float *__restrict__ bias, int accumulate, int act, float act_p, int k_chunk,
                                          float *__restrict__ part, int va, int vb, const float *__restrict__ gy, int gact, float gact_p,
                                          float *__restrict__ cs_hi, float *__restrict__ cs_lo, int kc,
                                          const unsigned int *__restrict__ nz_k, const unsigned int *__restrict__ nz_n, int axpy, float alpha) {
    static_assert(BM / TM * (BNW / TNT) == NT, "thread layout must cover the tile");
    static_assert(TNT % 4 == 0, "columns per thread come in groups of 4");
    constexpr int CG = BNW * 4 / TNT;  // spacing of a thread's column groups
    constexpr int A_PER = BM * BK / 4 / NT;   // float4 of the A tile per thread
    constexpr int B_PER = BNW * BK / 4 / NT;  // float4 of the B tile per thread
    static_assert(A_PER >= 1 && B_PER >= 1, "tile too small for the thread count");
    static_assert(!ASYNC_TN || (AT && BT), "direct shared copies require Tn storage");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool ASYNC = ASYNC_TN;
#else
    constexpr bool ASYNC = false;  // retain register staging without hardware cp.async
#endif

    // Two stages: the next tile is stored into one while the current one is read from the other
    __shared__ __align__(16) float As[2][BK][BM + PAD];
    __shared__ __align__(16) float Bs[2][BK][BNW + PAD];

    const int tid = threadIdx.x;
    const int tx = tid % (BNW / TNT), ty = tid / (BNW / TNT);
    // Tile-local column of a thread's j-th output column
    auto col_of = [&](int j) { return (j / 4) * CG + tx * 4 + (j % 4); };
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BNW;
    const int k_begin = blockIdx.z * k_chunk;
    const int k_end = min(K, k_begin + k_chunk);
    int ntiles = k_end > k_begin ? (k_end - k_begin + BK - 1) / BK : 0;
    // A block whose B columns are all zero has an all-zero sum: skip its k loop (block-uniform)
    if (EXTRA && nz_n) {
        bool any = false;
        for (int g = col0 >> 4; g < (min(N, col0 + BNW) + 15) >> 4; g++) any |= (nz_n[g >> 5] >> (g & 31)) & 1u;
        if (!any) ntiles = 0;
    }

    // Global -> register staging for one tile. Each float4 runs along the operand's contiguous
    // dimension: k for normal operands, m / n for transposed ones (va / vb: 16-byte aligned and
    // that dimension a multiple of 4; otherwise elementwise loads).
    float4 pa[A_PER], pb[B_PER];

    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < A_PER; i++) {
            int idx = tid + i * NT;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (AT) {
                // A stored K x M: 16 k rows x 32 groups of 4 m
                int p = idx / (BM / 4), r = (idx % (BM / 4)) * 4;
                int gp = k0 + p, gr = row0 + r;
                if (gp < k_end) {
                    const float *src = A + (size_t)gp * M + gr;
                    if (va && gr < M) {
                        v = *reinterpret_cast<const float4 *>(src);
                    } else {
                        if (gr < M) v.x = src[0];
                        if (gr + 1 < M) v.y = src[1];
                        if (gr + 2 < M) v.z = src[2];
                        if (gr + 3 < M) v.w = src[3];
                    }
                }
            } else {
                // A stored M x K: 128 m rows x 4 groups of 4 k
                int r = idx / (BK / 4), q = (idx % (BK / 4)) * 4;
                int gr = row0 + r, gp = k0 + q;
                if (gr < M) {
                    const float *src = A + (size_t)gr * K + gp;
                    if (va && gp < k_end) {
                        v = *reinterpret_cast<const float4 *>(src);
                    } else {
                        if (gp < k_end) v.x = src[0];
                        if (gp + 1 < k_end) v.y = src[1];
                        if (gp + 2 < k_end) v.z = src[2];
                        if (gp + 3 < k_end) v.w = src[3];
                    }
                }
            }
            pa[i] = v;
        }
#pragma unroll
        for (int i = 0; i < B_PER; i++) {
            int idx = tid + i * NT;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (BT) {
                // B stored K x N: 16 k rows x (BNW / 4) groups of 4 n
                int p = idx / (BNW / 4), c = (idx % (BNW / 4)) * 4;
                int gp = k0 + p, gc = col0 + c;
                if (gp < k_end) {
                    const float *src = B + (size_t)gp * N + gc;
                    if (vb && gc < N) {
                        v = *reinterpret_cast<const float4 *>(src);
                    } else {
                        if (gc < N) v.x = src[0];
                        if (gc + 1 < N) v.y = src[1];
                        if (gc + 2 < N) v.z = src[2];
                        if (gc + 3 < N) v.w = src[3];
                    }
                }
            } else {
                // B stored N x K: BNW n rows x 4 groups of 4 k
                int c = idx / (BK / 4), q = (idx % (BK / 4)) * 4;
                int gc = col0 + c, gp = k0 + q;
                if (gc < N) {
                    const float *src = B + (size_t)gc * K + gp;
                    if (vb && gp < k_end) {
                        v = *reinterpret_cast<const float4 *>(src);
                    } else {
                        if (gp < k_end) v.x = src[0];
                        if (gp + 1 < k_end) v.y = src[1];
                        if (gp + 2 < k_end) v.z = src[2];
                        if (gp + 3 < k_end) v.w = src[3];
                    }
                }
            }
            pb[i] = v;
        }
    };

    // Register staging -> shared memory, always laid out [k][m] / [k][n]
    auto store = [&](int s) {
#pragma unroll
        for (int i = 0; i < A_PER; i++) {
            int idx = tid + i * NT;
            if (AT) {
                int p = idx / (BM / 4), r = (idx % (BM / 4)) * 4;
                *reinterpret_cast<float4 *>(&As[s][p][r]) = pa[i];
            } else {
                int r = idx / (BK / 4), q = (idx % (BK / 4)) * 4;
                As[s][q][r] = pa[i].x;
                As[s][q + 1][r] = pa[i].y;
                As[s][q + 2][r] = pa[i].z;
                As[s][q + 3][r] = pa[i].w;
            }
        }
#pragma unroll
        for (int i = 0; i < B_PER; i++) {
            int idx = tid + i * NT;
            if (BT) {
                int p = idx / (BNW / 4), c = (idx % (BNW / 4)) * 4;
                *reinterpret_cast<float4 *>(&Bs[s][p][c]) = pb[i];
            } else {
                int c = idx / (BK / 4), q = (idx % (BK / 4)) * 4;
                Bs[s][q][c] = pb[i].x;
                Bs[s][q + 1][c] = pb[i].y;
                Bs[s][q + 2][c] = pb[i].z;
                Bs[s][q + 3][c] = pb[i].w;
            }
        }
    };

    // Aligned Tn operands already have the shared tile's [k][m/n] order. Copy directly,
    // without pa/pb registers. The separate kernel instantiation removes the unused
    // register loader/storer entirely. All row strides and vector origins are 16B aligned.
    auto copy_async = [&](int k0, int s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int i = 0; i < A_PER; i++) {
            int idx = tid + i * NT;
            int p = idx / (BM / 4), r = (idx % (BM / 4)) * 4;
            int gp = k0 + p, gr = row0 + r;
            bool valid = gp < k_end && gr < M;
            // Use a valid aligned base for zero-fill, never an out-of-allocation pointer.
            const float *src = valid ? A + (size_t)gp * M + gr : A;
            __pipeline_memcpy_async(&As[s][p][r], src, 16, valid ? 0 : 16);
        }
#pragma unroll
        for (int i = 0; i < B_PER; i++) {
            int idx = tid + i * NT;
            int p = idx / (BNW / 4), c = (idx % (BNW / 4)) * 4;
            int gp = k0 + p, gc = col0 + c;
            bool valid = gp < k_end && gc < N;
            const float *src = valid ? B + (size_t)gp * N + gc : B;
            __pipeline_memcpy_async(&Bs[s][p][c], src, 16, valid ? 0 : 16);
        }
        __pipeline_commit();
#endif
    };
    auto wait_async = [&]() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __pipeline_wait_prior(0);
#endif
    };

    float acc[TM][TNT], hi[TM][TNT];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TNT; j++) acc[i][j] = hi[i][j] = 0.0f;

    if (ntiles > 0) {
        if (ASYNC) {
            copy_async(k_begin, 0);
            wait_async();
        } else {
            load(k_begin);
            store(0);
        }
    }
    __syncthreads();

    int since_flush = 0;
    for (int t = 0; t < ntiles; t++) {
        const int cur = t & 1;
        // The other stage's last readers passed the preceding block barrier, so it is
        // safe to start overwriting it now while this stage's FMAs execute.
        if (t + 1 < ntiles) {
            if (ASYNC) copy_async(k_begin + (t + 1) * BK, cur ^ 1);
            else load(k_begin + (t + 1) * BK);
        }

        // k tiles start at multiples of BK = 16, so tile t is mask group (k_begin / 16 + t)
        const int g = (k_begin >> 4) + t;
        const bool skip = EXTRA && nz_k && !((__ldg(nz_k + (g >> 5)) >> (g & 31)) & 1u);
        if (!skip)
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[TM], b[TNT];
            float4 a0 = *reinterpret_cast<const float4 *>(&As[cur][kk][ty * TM]);
            float4 a1 = *reinterpret_cast<const float4 *>(&As[cur][kk][ty * TM + 4]);
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
#pragma unroll
            for (int g = 0; g < TNT / 4; g++) {
                float4 bg = *reinterpret_cast<const float4 *>(&Bs[cur][kk][g * CG + tx * 4]);
                b[g * 4] = bg.x; b[g * 4 + 1] = bg.y; b[g * 4 + 2] = bg.z; b[g * 4 + 3] = bg.w;
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TNT; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }

        // Each producer must complete its own copies before the cross-thread barrier.
        // That barrier publishes the next tile and retires all readers of this tile.
        if (t + 1 < ntiles) {
            if (ASYNC) wait_async();
            else store(cur ^ 1);
        }
        __syncthreads();

        since_flush += BK;
        if (since_flush >= kc) {
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TNT; j++) {
                    hi[i][j] = __fadd_rn(hi[i][j], acc[i][j]);
                    acc[i][j] = 0.0f;
                }
            since_flush = 0;
        }
    }
    // The block's sum as a double word with a zero low part (the finish adds bias / old C to it)
    float lo[TM][TNT];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TNT; j++) {
            hi[i][j] = __fadd_rn(hi[i][j], acc[i][j]);
            lo[i][j] = 0.0f;
        }

    // The A tile memory is free after the last barrier of the main loop
    static_assert(2 * (BM / TM) * BNW <= 2 * BK * (BM + PAD), "column-sum scratch does not fit");
    gemm_finish<BNW, TNT>(M, N, C, bias, accumulate, act, act_p, part, gy, gact, gact_p, cs_hi, cs_lo, EXTRA && axpy, alpha, hi, lo, &As[0][0][0], tid, tx, ty, row0,
                          col0, col_of);
}

#define GEMM_ARGS int M, int N, int K, const float *A, const float *B, float *C, const float *bias, int accumulate, int act, float act_p, int k_chunk, float *part, int va, int vb, const float *gy, int gact, float gact_p, float *cs_hi, float *cs_lo, int kc, const unsigned int *nz_k, const unsigned int *nz_n, int axpy, float alpha
#define GEMM_PASS M, N, K, A, B, C, bias, accumulate, act, act_p, k_chunk, part, va, vb, gy, gact, gact_p, cs_hi, cs_lo, kc, nz_k, nz_n, axpy, alpha

// 128 x 64 tiles, 256 threads, two blocks per SM (at most 128 registers per thread)
extern "C" __global__ void __launch_bounds__(256, 2) gemm_nt(GEMM_ARGS) { gemm_body<false, false, 64, 256, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_nn(GEMM_ARGS) { gemm_body<false, true, 64, 256, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_tn(GEMM_ARGS) { gemm_body<true, true, 64, 256, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_tt(GEMM_ARGS) { gemm_body<true, false, 64, 256, 4>(GEMM_PASS); }
// The same with the zero skips and the axpy finish compiled in
extern "C" __global__ void __launch_bounds__(256, 2) gemm_nt_z(GEMM_ARGS) { gemm_body<false, false, 64, 256, 4, true>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_nn_z(GEMM_ARGS) { gemm_body<false, true, 64, 256, 4, true>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_tn_z(GEMM_ARGS) { gemm_body<true, true, 64, 256, 4, true>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 2) gemm_tt_z(GEMM_ARGS) { gemm_body<true, false, 64, 256, 4, true>(GEMM_PASS); }
// 128 x 128 tiles, 512 threads, one block per SM: each loaded tile value is reused by twice as
// many outputs (for wide layers)
extern "C" __global__ void __launch_bounds__(512, 1) gemm_nt_w(GEMM_ARGS) { gemm_body<false, false, 128, 512, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(512, 1) gemm_nn_w(GEMM_ARGS) { gemm_body<false, true, 128, 512, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(512, 1) gemm_tn_w(GEMM_ARGS) { gemm_body<true, true, 128, 512, 4>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(512, 1) gemm_tt_w(GEMM_ARGS) { gemm_body<true, false, 128, 512, 4>(GEMM_PASS); }
// 128 x 128 tiles, 256 threads with 8 x 8 outputs each: twice the FMAs per shared-memory read of
// the 8 x 4 layouts (more registers, so one block per SM)
extern "C" __global__ void __launch_bounds__(256, 1) gemm_nt_x(GEMM_ARGS) { gemm_body<false, false, 128, 256, 8>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm_nn_x(GEMM_ARGS) { gemm_body<false, true, 128, 256, 8>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm_tn_x(GEMM_ARGS) { gemm_body<true, true, 128, 256, 8>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm_tt_x(GEMM_ARGS) { gemm_body<true, false, 128, 256, 8>(GEMM_PASS); }

// Resource-isolated direct-copy variants. Host dispatch requires va && vb; older target
// architectures instantiate the original register-staged body instead. No arithmetic changes.
extern "C" __global__ void __launch_bounds__(256, 2) gemm_tn_async(GEMM_ARGS) { gemm_body<true, true, 64, 256, 4, false, true>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(512, 1) gemm_tn_async_w(GEMM_ARGS) { gemm_body<true, true, 128, 512, 4, false, true>(GEMM_PASS); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm_tn_async_x(GEMM_ARGS) { gemm_body<true, true, 128, 256, 8, false, true>(GEMM_PASS); }

// Sums the k-split partials of each element (in split order, deterministic) and finishes like
// gemm_body (without the fused column sums: the host runs col_sums afterwards in that case)
extern "C" __global__ void gemm_reduce(int M, int N, int splits, const float *part, float *C, const float *bias, int accumulate, int act,
                                       float act_p, const float *gy, int gact, float gact_p, int axpy, float alpha) {
    size_t n = (size_t)M * N;
    for (size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x; o < n; o += (size_t)gridDim.x * blockDim.x) {
        float h = 0.0f, l = 0.0f;
        for (int z = 0; z < splits; z++) dw_add(h, l, part[(size_t)z * n + o]);
        if (bias) dw_add(h, l, bias[o % N]);
        if (accumulate) dw_add(h, l, C[o]);
        float v = act_fwd(act, act_p, __fadd_rn(h, l));
        if (gy) v = act_grad(gact, gact_p, gy[o], v);
        if (axpy) v = fmaf(alpha, v, C[o]);
        C[o] = v;
    }
}

// ---- elementwise ----

// g *= f'(z), from the activation output y (matches rlf_nn::Activation::backprop exactly)
extern "C" __global__ void act_backward(int n, int code, float p, const float *y, float *g) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float yi = y[i];
        switch (code) {
            case 1: if (yi <= 0.0f) g[i] = 0.0f; break;
            case 2: if (yi < 0.0f) g[i] = __fmul_rn(g[i], p); break;
            case 3: g[i] = __fmul_rn(g[i], __fmul_rn(__fsub_rn(1.0f, yi), __fadd_rn(1.0f, yi))); break;
            default: break;
        }
    }
}


extern "C" __global__ void scale(int n, float s, float *x) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = __fmul_rn(x[i], s);
}

// y += a * x, one rounding per element (fused multiply-add)
extern "C" __global__ void axpy(int n, float a, const float *x, float *y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = fmaf(a, x[i], y[i]);
}

// ---- reductions ----

// Column sums of X (rows x cols): grid (ceil(cols / 256), chunks), chunk z covers rows_per_chunk rows.
// Writes double-word partials [z][cols].
extern "C" __global__ void col_sums_partial(int rows, int cols, int rows_per_chunk, const float *X, float *part_hi, float *part_lo) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    int r0 = blockIdx.y * rows_per_chunk, r1 = min(rows, r0 + rows_per_chunk);
    float acc = 0.0f, hi = 0.0f, lo = 0.0f;
    int cnt = 0;
    for (int r = r0; r < r1; r++) {
        acc = __fadd_rn(acc, X[(size_t)r * cols + c]);
        if (++cnt == KC) {
            dw_add(hi, lo, acc);
            acc = 0.0f;
            cnt = 0;
        }
    }
    dw_add(hi, lo, acc);
    part_hi[(size_t)blockIdx.y * cols + c] = hi;
    part_lo[(size_t)blockIdx.y * cols + c] = lo;
}

extern "C" __global__ void col_sums_final(int cols, int chunks, const float *part_hi, const float *part_lo, float *out, int accumulate) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float h = 0.0f, l = 0.0f;
    for (int z = 0; z < chunks; z++) dw_add_dw(h, l, part_hi[(size_t)z * cols + c], part_lo[(size_t)z * cols + c]);
    if (accumulate) dw_add(h, l, out[c]);
    out[c] = __fadd_rn(h, l);
}

// Σ x² per block (blockDim 256), double-word, tree-reduced in a fixed order. Output [gridDim.x] pairs.
extern "C" __global__ void sumsq_partial(int n, const float *x, float *out_hi, float *out_lo) {
    __shared__ float sh[256], sl[256];
    float acc = 0.0f, hi = 0.0f, lo = 0.0f;
    int cnt = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc = fmaf(x[i], x[i], acc);
        if (++cnt == KC) {
            dw_add(hi, lo, acc);
            acc = 0.0f;
            cnt = 0;
        }
    }
    dw_add(hi, lo, acc);
    sh[threadIdx.x] = hi;
    sl[threadIdx.x] = lo;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float h = sh[threadIdx.x], l = sl[threadIdx.x];
            dw_add_dw(h, l, sh[threadIdx.x + s], sl[threadIdx.x + s]);
            sh[threadIdx.x] = h;
            sl[threadIdx.x] = l;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_hi[blockIdx.x] = sh[0];
        out_lo[blockIdx.x] = sl[0];
    }
}

// ---- PPO ----

// dst[r * dim + j] = src[idx[r] * dim + j], as raw 32-bit words (bit-exact for floats and ints)
extern "C" __global__ void gather_rows(int rows, int dim, const int *idx, const uint32_t *src, uint32_t *dst) {
    size_t n = (size_t)rows * dim;
    for (size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x; o < n; o += (size_t)gridDim.x * blockDim.x) {
        size_t r = o / dim, j = o % dim;
        dst[o] = src[(size_t)idx[r] * dim + j];
    }
}

// Block-wide sum of NS double-word stats into part[blockIdx.x][NS][2] (fixed tree order).
// sh must hold 2 * NS * 256 floats; blockDim must be 256.
template <int NS>
__device__ __forceinline__ void block_stats(float (&hi)[NS], float (&lo)[NS], float *sh, float *part) {
    const int t = threadIdx.x;
    for (int k = 0; k < NS; k++) {
        sh[(2 * k) * 256 + t] = hi[k];
        sh[(2 * k + 1) * 256 + t] = lo[k];
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            for (int k = 0; k < NS; k++) {
                float h = sh[(2 * k) * 256 + t], l = sh[(2 * k + 1) * 256 + t];
                dw_add_dw(h, l, sh[(2 * k) * 256 + t + s], sh[(2 * k + 1) * 256 + t + s]);
                sh[(2 * k) * 256 + t] = h;
                sh[(2 * k + 1) * 256 + t] = l;
            }
        }
        __syncthreads();
    }
    if (t == 0)
        for (int k = 0; k < NS; k++) {
            part[(blockIdx.x * NS + k) * 2] = sh[(2 * k) * 256];
            part[(blockIdx.x * NS + k) * 2 + 1] = sh[(2 * k + 1) * 256];
        }
}

// Nonnegative k3 KL estimate with no cancellation near zero (matches rlf_ppo::loss).
__device__ __forceinline__ float kl_from_log_ratio(float x) {
    if (isinf(x)) return INFINITY;
    if (fabsf(x) <= 0.25f) {
        float p = fmaf(x, 1.0f / 5040.0f, 1.0f / 720.0f);
        p = fmaf(x, p, 1.0f / 120.0f);
        p = fmaf(x, p, 1.0f / 24.0f);
        p = fmaf(x, p, 1.0f / 6.0f);
        p = fmaf(x, p, 0.5f);
        return __fmul_rn(__fmul_rn(x, x), p);
    }
    return __fsub_rn(expm1f(x), x);
}

// Clipped-surrogate PPO loss with entropy bonus, one thread per row (same math as rlf_ppo::loss::policy_loss).
// Writes dLoss/dlogits (rows x n) and per-block sums of: -min(surr1, surr2), entropy, (r - 1) - ln r, clipped.
extern "C" __global__ void __launch_bounds__(256) ppo_policy_loss(int rows, int n, const float *logits, const uint32_t *actions, const float *old_logp,
                                                                 const float *adv, float clip, float ent_coef, float inv_m, float *d_logits, float *part) {
    __shared__ float sh[2 * 4 * 256];
    float hi[4] = {0, 0, 0, 0}, lo[4] = {0, 0, 0, 0};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        const float *z = logits + (size_t)i * n;
        float *d = d_logits + (size_t)i * n;
        float m = -INFINITY;
        for (int j = 0; j < n; j++) m = fmaxf(m, z[j]);
        float sh_ = 0.0f, sl = 0.0f;
        for (int j = 0; j < n; j++) dw_add(sh_, sl, expf(__fsub_rn(z[j], m)));
        float log_sum = logf(__fadd_rn(sh_, sl));
        // Entropy H = -sum p lp
        float hh = 0.0f, hl = 0.0f;
        for (int j = 0; j < n; j++) {
            float lp = __fsub_rn(__fsub_rn(z[j], m), log_sum);
            dw_add(hh, hl, -__fmul_rn(expf(lp), lp));
        }
        float h = __fadd_rn(hh, hl);
        int a = (int)actions[i];
        float lp_a = __fsub_rn(__fsub_rn(z[a], m), log_sum);
        float log_ratio = __fsub_rn(lp_a, old_logp[i]);
        float ratio = expf(log_ratio);
        float surr1 = __fmul_rn(ratio, adv[i]);
        float surr2 = __fmul_rn(fminf(fmaxf(ratio, 1.0f - clip), 1.0f + clip), adv[i]);
        float g_a = surr1 <= surr2 ? __fmul_rn(__fmul_rn(-adv[i], ratio), inv_m) : 0.0f;
        float ent_scale = __fmul_rn(ent_coef, inv_m);
        for (int j = 0; j < n; j++) {
            float lp = __fsub_rn(__fsub_rn(z[j], m), log_sum);
            float p = expf(lp);
            float surrogate = j == a ? __fmul_rn(g_a, __fsub_rn(1.0f, p)) : __fmul_rn(-g_a, p);
            d[j] = fmaf(__fmul_rn(ent_scale, p), __fadd_rn(lp, h), surrogate);
        }
        hi[0] = -fminf(surr1, surr2);
        hi[1] = h;
        hi[2] = kl_from_log_ratio(log_ratio);
        hi[3] = fabsf(__fsub_rn(ratio, 1.0f)) > clip ? 1.0f : 0.0f;
    }
    block_stats<4>(hi, lo, sh, part);
}

// log-softmax of row z (n logits) at action a, with the same operations as ppo_policy_loss
__device__ __forceinline__ float action_log_prob(const float *z, int n, int a) {
    float m = -INFINITY;
    for (int j = 0; j < n; j++) m = fmaxf(m, z[j]);
    float sh = 0.0f, sl = 0.0f;
    for (int j = 0; j < n; j++) dw_add(sh, sl, expf(__fsub_rn(z[j], m)));
    return __fsub_rn(__fsub_rn(z[a], m), logf(__fadd_rn(sh, sl)));
}

// One thread per row: the log-probability of the row's action under these logits
extern "C" __global__ void action_logp(int rows, int n, const float *logits, const uint32_t *actions, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) out[i] = action_log_prob(logits + (size_t)i * n, n, (int)actions[i]);
}

// action_logp for the rows whose rollout index idx[i] is a multiple of stride, written to
// out[idx[i] / stride] (the KL guard's reference layout)
extern "C" __global__ void action_logp_scatter(int rows, int n, const float *logits, const uint32_t *actions, const uint32_t *idx, int stride, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && idx[i] % (uint32_t)stride == 0) out[idx[i] / (uint32_t)stride] = action_log_prob(logits + (size_t)i * n, n, (int)actions[i]);
}

// Bit g of nz is set when any of columns [16g, 16g + 16) of X (rows x cols, cols <= 1024) holds a
// value other than +-0 (NaN counts). nz (2 words) must start zeroed. Atomic ORs: order-independent.
extern "C" __global__ void nonzero_col_groups(int rows, int cols, const float *x, unsigned int *nz) {
    unsigned long long mask = 0;
    int n = rows * cols;
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < n; o += gridDim.x * blockDim.x)
        if (x[o] != 0.0f) mask |= 1ull << ((o % cols) >> 4);
    unsigned int lo = __reduce_or_sync(0xffffffffu, (unsigned int)mask), hi = __reduce_or_sync(0xffffffffu, (unsigned int)(mask >> 32));
    if ((threadIdx.x & 31) == 0) {
        if (lo) atomicOr(nz, lo);
        if (hi) atomicOr(nz + 1, hi);
    }
}

// Approximate KL(reference || these logits) over the rows' actions: per-block sums of
// (r - 1) - ln r, r = p / p_ref (same estimator as the loss). Only rows whose rollout index
// idx[i] is a multiple of `stride` count; their reference log-probability is ref_logp[idx / stride].
extern "C" __global__ void __launch_bounds__(256) ppo_kl(int rows, int n, const float *logits, const uint32_t *actions, const uint32_t *idx, int stride,
                                                        const float *ref_logp, float *part) {
    __shared__ float sh[2 * 256];
    float hi[1] = {0}, lo[1] = {0};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && idx[i] % (uint32_t)stride == 0)
        hi[0] = kl_from_log_ratio(__fsub_rn(action_log_prob(logits + (size_t)i * n, n, (int)actions[i]), ref_logp[idx[i] / (uint32_t)stride]));
    block_stats<1>(hi, lo, sh, part);
}

// 0.5 * mean((v - target)^2): writes d_v = (v - target) / M and per-block sums of (v - target)^2
extern "C" __global__ void __launch_bounds__(256) ppo_value_loss(int rows, const float *v, const float *target, float inv_m, float *d_v, float *part) {
    __shared__ float sh[2 * 256];
    float hi[1] = {0}, lo[1] = {0};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        float e = __fsub_rn(v[i], target[i]);
        d_v[i] = __fmul_rn(e, inv_m);
        hi[0] = __fmul_rn(e, e);
    }
    block_stats<1>(hi, lo, sh, part);
}

// ---- rollout collection ----

// out = clamp((raw - mean) * inv_std, -clip, clip), elementwise per column (matches
// rlf_ppo::normalize::ObsNormalizer::apply bit for bit)
extern "C" __global__ void normalize_obs(int rows, int dim, const float *raw, const float *mean, const float *inv_std, float clip, float *out) {
    size_t n = (size_t)rows * dim;
    for (size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x; o < n; o += (size_t)gridDim.x * blockDim.x) {
        int j = (int)(o % dim);
        float v = __fmul_rn(__fsub_rn(raw[o], mean[j]), inv_std[j]);
        out[o] = fminf(fmaxf(v, -clip), clip);
    }
}

// xoshiro256++ (same generator as rlf_common::Rng)
__device__ __forceinline__ uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
__device__ __forceinline__ uint64_t xoshiro_next(uint64_t *s) {
    uint64_t result = rotl64(s[0] + s[3], 23) + s[0];
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

// One thread per row: log-softmax of the logits, then an action by inverse CDF with that row's
// own RNG stream (state: 4 x u64 per row). Writes the action and its log-probability.
// Sample directly from shifted exponentials. Their sum is already available, so the inverse
// CDF needs two exponential passes instead of three; only the selected action needs a log-prob.
extern "C" __global__ void sample_actions(int rows, int n, const float *logits, uint64_t *rng, uint32_t *actions, float *logp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float *z = logits + (size_t)i * n;
    float m = -INFINITY;
    for (int j = 0; j < n; j++) m = fmaxf(m, z[j]);
    float sh = 0.0f, sl = 0.0f;
    for (int j = 0; j < n; j++) dw_add(sh, sl, expf(__fsub_rn(z[j], m)));
    float log_sum = logf(__fadd_rn(sh, sl));
    uint64_t *s = rng + (size_t)i * 4;
    float u01 = (float)(xoshiro_next(s) >> 40) * (1.0f / 16777216.0f);
    float u = __fmul_rn(u01, __fadd_rn(sh, sl));
    float ch = 0.0f, cl = 0.0f;
    int pick = -1, last_nonzero = 0;
    for (int j = 0; j < n; j++) {
        float p = expf(__fsub_rn(z[j], m));
        if (p > 0.0f) last_nonzero = j;
        dw_add(ch, cl, p);
        if (pick < 0 && u < __fadd_rn(ch, cl)) pick = j;
    }
    if (pick < 0) pick = last_nonzero;
    actions[i] = (uint32_t)pick;
    logp[i] = __fsub_rn(__fsub_rn(z[pick], m), log_sum);
}

// Integer loads/stores preserve NaN payloads and signed zeros in the inference outputs.
extern "C" __global__ void split_actor_value(int rows, int actions, const uint32_t *joint, uint32_t *logits, uint32_t *values) {
    if (!logits) {
        if (values) {
            for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
                values[r] = joint[(size_t)r * (actions + 1) + actions];
        }
        return;
    }
    const int stride = actions + 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * stride; i += gridDim.x * blockDim.x) {
        int r = i / stride, c = i % stride;
        if (c < actions) logits[(size_t)r * actions + c] = joint[i];
        else if (values) values[r] = joint[i];
    }
}

extern "C" __global__ void pack_actor_value_grads(int rows, int actions, const uint32_t *d_logits, const float *d_values, float coef,
                                                  const float *policy_stats, const float *value_stats, uint32_t *out) {
    __shared__ int invalid_stats;
    if (policy_stats || value_stats) {
        if (threadIdx.x == 0) {
            int invalid = 0;
            // POLICY_STATS / VALUE_STATS double-word loss summaries.
            if (policy_stats) for (int i = 0; i < 8; ++i) invalid |= !isfinite(policy_stats[i]);
            if (value_stats) for (int i = 0; i < 2; ++i) invalid |= !isfinite(value_stats[i]);
            invalid_stats = invalid;
        }
        __syncthreads();
        if (invalid_stats) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * (actions + 1); i += gridDim.x * blockDim.x)
                out[i] = 0x7fc00000u;
            return;
        }
    }
    const int stride = actions + 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * stride; i += gridDim.x * blockDim.x) {
        int r = i / stride, c = i % stride;
        if (c < actions) out[i] = d_logits ? d_logits[(size_t)r * actions + c] : 0;
        else out[i] = d_values ? __float_as_uint(__fmul_rn(coef, d_values[r])) : 0;
    }
}

// ---- device-side training control (no host round trips per minibatch) ----

// Sums NS double-word block partials (layout [blocks][NS][2], as written by block_stats) in block
// order into out[NS][2]: the same order as the host's CompSum loop, so identical results
extern "C" __global__ void reduce_block_stats(int blocks, int ns, const float *part, float *out) {
    int k = threadIdx.x;
    if (k >= ns) return;
    float h = 0.0f, l = 0.0f;
    for (int b = 0; b < blocks; b++) dw_add_dw(h, l, part[((size_t)b * ns + k) * 2], part[((size_t)b * ns + k) * 2 + 1]);
    out[k * 2] = h;
    out[k * 2 + 1] = l;
}

// From the sumsq_partial double-words: ctl = [norm, clip factor, 1 if finite else 0]. Same order and
// operations as the host path (CompSum over blocks, sqrt, max / norm), so identical results.
__device__ __forceinline__ void make_norm_ctl(int blocks, const float *hi, const float *lo, float max_norm, float *ctl) {
    float h = 0.0f, l = 0.0f;
    for (int b = 0; b < blocks; b++) dw_add_dw(h, l, hi[b], lo[b]);
    float norm = __fsqrt_rn(__fadd_rn(h, l));
    bool finite = isfinite(norm);
    ctl[0] = norm;
    ctl[1] = (finite && norm > max_norm) ? __fdiv_rn(max_norm, norm) : 1.0f;
    ctl[2] = finite ? 1.0f : 0.0f;
}

extern "C" __global__ void norm_clip_ctl(int blocks, const float *hi, const float *lo, float max_norm, float *ctl) {
    if (threadIdx.x == 0) make_norm_ctl(blocks, hi, lo, max_norm, ctl);
}

// Native CPU bias coefficients preserve the host platform's powi rounding exactly. The device
// accepted-step count selects the entry, so rejected gradients never consume a bias correction.
__device__ __forceinline__ void prepare_adam(bool accept, uint64_t *count, float *scalars, float lr,
                                            const float *bias, uint64_t base, int entries, uint64_t expected_generation) {
    scalars[2] = accept ? 1.0f : 0.0f;
    if (!accept) return;
    uint64_t t = *count;
    if (t != UINT64_MAX) ++t;
    uint64_t offset = t > base ? t - base - 1 : 0;
    uint64_t generation = (uint64_t)__float_as_uint(bias[0]) | ((uint64_t)__float_as_uint(bias[1]) << 32);
    // Host submissions conservatively refill before reaching this limit. Graph replays cannot
    // silently run beyond their captured window or use a window replaced by a later refill.
    if (generation != expected_generation || t < base || (t == base && t != UINT64_MAX) || offset >= (uint64_t)entries) {
        scalars[2] = 0.0f;
        asm volatile("trap;");
        return;
    }
    *count = t;
    scalars[0] = __fdiv_rn(lr, bias[2 + offset * 2]);
    scalars[1] = bias[2 + offset * 2 + 1];
}

// Raw APIs share the exact same device clock as the fused norm-control path.
extern "C" __global__ void adam_prepare(int n, const float *g, const float *ctl, uint64_t *count, float *scalars, float lr,
                                       const float *bias, uint64_t base, int entries, uint64_t expected_generation) {
    if (ctl) {
        if (threadIdx.x == 0) prepare_adam(ctl[2] != 0.0f, count, scalars, lr, bias, base, entries, expected_generation);
        return;
    }
    int invalid = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) invalid |= !isfinite(g[i]);
    int any_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) prepare_adam(!any_invalid, count, scalars, lr, bias, base, entries, expected_generation);
}

// Large raw updates check finite gradients in parallel, without serializing all reads onto one SM.
extern "C" __global__ void adam_finite_partial(int n, const float *g, uint32_t *invalid_flags) {
    int invalid = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        invalid |= !isfinite(g[i]);
    int any_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) invalid_flags[blockIdx.x] = (uint32_t)any_invalid;
}

extern "C" __global__ void adam_prepare_flags(int blocks, const uint32_t *invalid_flags,
                                              uint64_t *count, float *scalars, float lr, const float *bias, uint64_t base, int entries, uint64_t expected_generation) {
    int invalid = 0;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) invalid |= invalid_flags[i] != 0;
    int any_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) prepare_adam(!any_invalid, count, scalars, lr, bias, base, entries, expected_generation);
}

extern "C" __global__ void norm_clip_adam_ctl(int blocks, const float *hi, const float *lo, float max_norm, float *ctl,
                                             uint64_t *count, float *scalars, float lr, const float *bias, uint64_t base, int entries, uint64_t expected_generation) {
    if (threadIdx.x != 0) return;
    make_norm_ctl(blocks, hi, lo, max_norm, ctl);
    prepare_adam(ctl[2] != 0.0f, count, scalars, lr, bias, base, entries, expected_generation);
}

// adam_step with the gradient clip factor and the non-finite gate read from ctl (see norm_clip_ctl).
// g * factor is the same rounding as the separate scale pass did, so identical results.
extern "C" __global__ void adam_step_ctl(int n, float *p, const float *g, float *m, float *v, float b1, float b2, float eps,
                                         const float *scalars, const float *ctl) {
    if (scalars[2] == 0.0f) return;
    const float step_size = scalars[0], bc2_sqrt = scalars[1];
    const float f = ctl ? ctl[1] : 1.0f;
    const float one_m_b1 = __fsub_rn(1.0f, b1), one_m_b2 = __fsub_rn(1.0f, b2);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gi = f == 1.0f ? g[i] : __fmul_rn(g[i], f);
        float mi = fmaf(one_m_b1, __fsub_rn(gi, m[i]), m[i]);
        float vi = fmaf(one_m_b2, __fsub_rn(__fmul_rn(gi, gi), v[i]), v[i]);
        m[i] = mi;
        v[i] = vi;
        float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(vi), bc2_sqrt), eps);
        p[i] = __fsub_rn(p[i], __fdiv_rn(__fmul_rn(step_size, mi), denom));
    }
}
