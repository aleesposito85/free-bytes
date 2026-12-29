#include "ncx_pack.hpp"
#include "z2.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__device__ __forceinline__ float e2m1(uint32_t n) {
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    const float mag = e ? (1.0f + 0.5f * (float)m) * (float)(1u << (e - 1u)) : 0.5f * (float)m;
    return (n & 8u) ? -mag : mag;
}
__device__ __forceinline__ float sc(int e) { return __int_as_float(e << 23); }

template <int R, int C>
__global__ void k_base(const uint8_t* __restrict__ mats, size_t stride, const float* __restrict__ xs, float* __restrict__ y, int nrows) {
    __shared__ float x[C];
    const int row0 = blockIdx.x * 8;
    const int mi = row0 / R;
    for (int i = threadIdx.x; i < C; i += blockDim.x) x[i] = xs[(size_t)mi * C + i];
    __syncthreads();
    const int gr = row0 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gr >= nrows) return;
    const int r = gr % R;
    const uint8_t* m = mats + (size_t)mi * stride;
    const uint8_t* sq = m + (size_t)R * C / 2;
    float acc = 0.f;
    for (int ch = lane; ch < C / 8; ch += 32) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(m + (size_t)r * (C / 2) + (size_t)ch * 4);
        float a = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) a = fmaf(e2m1((w >> (4 * k)) & 15u), x[ch * 8 + k], a);
        acc = fmaf(a, sc(ncx::mxsq_exp(sq, R, C, r, ch >> 2)), acc);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[gr] = acc;
}

template <int R, int C>
__global__ void k_z2(const uint8_t* __restrict__ mats, const uint32_t* __restrict__ moff, z2::Layout L0, const float* __restrict__ xs, float* __restrict__ y, int nrows) {
    __shared__ float x[C];
    const int row0 = blockIdx.x * 8;
    const int mi = row0 / R;
    for (int i = threadIdx.x; i < C; i += blockDim.x) x[i] = xs[(size_t)mi * C + i];
    __syncthreads();
    const int gr = row0 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gr >= nrows) return;
    const int r = gr % R;
    const uint8_t* m = mats + moff[mi];
    const uint32_t S = L0.S, ng = L0.ng, streams = L0.streams;
    const uint8_t* pairs = m + S + 4 * ng;
    uint32_t part = 0;
    for (int i = (r & ~(z2::G - 1)) + lane; i < r; i += 32) part += (uint32_t)((C - pairs[i] + 1) / 2);
    for (int o = 16; o; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    const uint8_t* rs = m + streams + *reinterpret_cast<const uint32_t*>(m + S + 4 * (r / z2::G)) + part;
    const int n = C - pairs[r];
    const int seg = (n + 31) / 32, lo = min(n, lane * seg), hi = min(n, lo + seg);
    int cnt = 0;
    for (int i = lo; i < hi; ++i) cnt += (((rs[i >> 1] >> (4 * (i & 1))) & 15) == 8) ? 2 : 1;
    int incl = cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    int idx = incl - cnt, curb = -1;
    float acc = 0.f, a = 0.f, s = 0.f;
    for (int i = lo; i < hi; ++i) {
        const uint32_t code = (rs[i >> 1] >> (4 * (i & 1))) & 15u;
        if (code == 8u) { idx += 2; continue; }
        const int b = idx >> 5;
        if (b != curb) {
            acc = fmaf(a, s, acc);
            a = 0.f;
            curb = b;
            s = sc(ncx::mxsq_exp(m, R, C, r, b));
        }
        a = fmaf(e2m1(code), x[idx], a);
        ++idx;
    }
    acc = fmaf(a, s, acc);
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[gr] = acc;
}

template <int R, int C>
static void run(ncx::Pack& p, int k, int nexp) {
    std::vector<int> pick;
    for (size_t i = 0; i < p.experts.size() && (int)pick.size() < nexp; i += 7)
        if (p.experts[i].c1 == ncx::C_MXFP4 && p.experts[i].c2 == ncx::C_MXFP4) pick.push_back((int)i);
    const size_t base_stride = ((size_t)R * C / 2 + 98304 + 63) & ~(size_t)63;
    std::vector<uint8_t> hb(base_stride * pick.size(), 0), hz, buf(4u << 20), out;
    std::vector<uint32_t> moff;
    z2::Layout L0{};
    size_t zbytes = 0, bbytes = 0;
    size_t kept = 0;
    for (size_t j = 0; j < pick.size(); ++j) {
        const ncx::Expert& x = p.experts[(size_t)pick[j]];
        p.pread_expert(x, buf.data());
        const uint8_t* mraw = buf.data() + (k ? x.w2off : 0);
        const z2::Layout L = z2::encode(mraw, R, C, out);
        if (kept == 0) L0 = L;
        if (L.S != L0.S || L.ng != L0.ng || L.streams != L0.streams) continue;
        uint8_t* dst = hb.data() + kept * base_stride;
        std::memcpy(dst, mraw, (size_t)R * C / 2);
        ncx::mxsq_pack(mraw + (size_t)R * C / 2, R, C, dst + (size_t)R * C / 2);
        bbytes += (size_t)R * C / 2 + L.S;
        moff.push_back((uint32_t)hz.size());
        hz.insert(hz.end(), out.begin(), out.end());
        zbytes += L.total;
        ++kept;
    }
    const int nm = (int)moff.size(), nrows = nm * R;
    std::vector<float> hx((size_t)nm * C);
    srand(1);
    for (auto& v : hx) v = (float)rand() / RAND_MAX - 0.5f;
    uint8_t *db, *dz;
    uint32_t* dmo;
    float *dx, *y1, *y2;
    CK(cudaMalloc(&db, hb.size()));
    CK(cudaMalloc(&dz, hz.size()));
    CK(cudaMalloc(&dmo, moff.size() * 4));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&y1, (size_t)nrows * 4));
    CK(cudaMalloc(&y2, (size_t)nrows * 4));
    CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dz, hz.data(), hz.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmo, moff.data(), moff.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    std::vector<uint32_t> keep;
    const int blocks = (nrows + 7) / 8;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float tb = 0, tz = 0;
    for (int rep = 0; rep < 12; ++rep) {
        float ms;
        cudaEventRecord(a);
        k_base<R, C><<<blocks, 256>>>(db, base_stride, dx, y1, nrows);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        if (rep >= 2) tb += ms;
        cudaEventRecord(a);
        k_z2<R, C><<<blocks, 256>>>(dz, dmo, L0, dx, y2, nrows);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        if (rep >= 2) tz += ms;
    }
    CK(cudaGetLastError());
    std::vector<float> h1(nrows), h2(nrows);
    CK(cudaMemcpy(h1.data(), y1, (size_t)nrows * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), y2, (size_t)nrows * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (int i = 0; i < nrows; ++i) { num += (h1[i] - h2[i]) * (double)(h1[i] - h2[i]); den += (double)h1[i] * h1[i]; }
    tb /= 10;
    tz /= 10;
    std::printf("w%d, %d matrices: squeeze %.1f MB %.3f ms (%.0f GB/s) | (0,0) %.1f MB %.3f ms (%.0f GB/s) | time %+.1f%%, size %+.2f%%, rel err %.1e\n", k + 1, nm,
                bbytes / 1e6, tb, bbytes / 1e6 / tb, zbytes / 1e6, tz, zbytes / 1e6 / tz, 100 * (tz / tb - 1), 100.0 * ((double)zbytes / bbytes - 1), std::sqrt(num / den));
    cudaFree(db); cudaFree(dz); cudaFree(dmo); cudaFree(dx); cudaFree(y1); cudaFree(y2);
}

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 3 || !p.open(argv[1], err)) return 1;
    CK(cudaSetDevice(std::atoi(argv[2])));
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, std::atoi(argv[2]));
    std::printf("GPU %s\n", pr.name);
    run<4096, 768>(p, 0, 150);
    run<768, 4096>(p, 1, 150);
    return 0;
}
