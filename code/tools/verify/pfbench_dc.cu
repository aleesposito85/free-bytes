#include "ncx_kernels.cu"
#include "ncx_pack.hpp"
#include "ncx_mxsq.hpp"
#include <algorithm>
#include <random>
#include <string>
#include <vector>
using namespace ncx;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static constexpr uint32_t NIB = 4096u * 768u / 2u;

struct Fmt { const char* name; int mode; };

static bool build(const uint8_t* raw, uint32_t w2off, int mode, std::vector<uint8_t>& out, uint32_t& ow2, int& c1, int& c2) {
    const uint8_t* w1 = raw;
    const uint8_t* w2 = raw + w2off;
    out.assign((size_t)2 * (w2off + 768u * 2048u + 768u * 128u) + 8192, 0);
    uint8_t* d = out.data();
    uint32_t n1 = 0;
    const bool v3 = mode == 13 || mode == 14 || mode == 16, dead = mode == 12 || mode == 14 || mode == 15 || mode == 16, cmp = mode == 15 || mode == 16;
    uint32_t a, b;
    if (mode == 9) {
        std::memcpy(d, raw, w2off + NIB + 768u * 128u);
        ow2 = w2off; c1 = c2 = DC_MX;
        out.resize(w2off + NIB + 768u * 128u);
        return true;
    }
    if (dead) {
        uint64_t bm[64];
        mxd_live_map(w2, bm);
        std::vector<uint8_t> lsc;
        const int nl = mxd_gather_scales(w1, bm, lsc);
        const bool ok3 = v3 && mxs3_plan(lsc.data(), nl, 768, &a, &b);
        n1 = mxd_pack_w1(w1, bm, d, ok3);
        c1 = ok3 ? DC_MXD3 : DC_MXD;
    } else {
        std::memcpy(d, w1, NIB);
        if (v3 && mxs3_plan(w1 + NIB, 4096, 768, &a, &b)) { n1 = NIB + mxs3_pack(w1 + NIB, 4096, 768, d + NIB); c1 = DC_MXS3; }
        else { const uint32_t nw = mxsq_pack(w1 + NIB, 4096, 768, d + NIB); n1 = NIB + mxsq_scale_bytes(4096, 768, nw); c1 = DC_MXS; }
    }
    n1 = (n1 + 255u) & ~255u;
    uint8_t* d2 = d + n1;
    uint32_t n2;
    if (cmp) {
        uint64_t bm[64];
        mxd_live_map(w2, bm);
        bool u3 = false;
        n2 = mxc_pack_w2(w2, 768, 4096, bm, d2, v3, &u3);
        c2 = u3 ? DC_MXC3 : DC_MXC;
        ow2 = n1;
        out.resize(n1 + n2);
        return true;
    }
    std::memcpy(d2, w2, NIB);
    if (v3 && mxs3_plan(w2 + NIB, 768, 4096, &a, &b)) { n2 = NIB + mxs3_pack(w2 + NIB, 768, 4096, d2 + NIB); c2 = DC_MXS3; }
    else { const uint32_t nw = mxsq_pack(w2 + NIB, 768, 4096, d2 + NIB); n2 = NIB + mxsq_scale_bytes(768, 4096, nw); c2 = DC_MXS; }
    ow2 = n1;
    out.resize(n1 + n2);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("usage: pfbench <pack> <device> <slot> [nexp] [modes e.g. 9,10,12,13,14] [prefill T list]\n"); return 1; }
    Pack pk;
    std::string err;
    if (!pk.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 1; }
    const int dev = std::atoi(argv[2]), slot = std::atoi(argv[3]);
    const int nexp = argc > 4 ? std::atoi(argv[4]) : 512;
    std::vector<int> modes = {9, 10, 12, 13, 14};
    if (argc > 5) { modes.clear(); for (char* t = std::strtok(argv[5], ","); t; t = std::strtok(nullptr, ",")) modes.push_back(std::atoi(t)); }
    std::vector<int> pts;
    if (argc > 6) for (char* t = std::strtok(argv[6], ","); t; t = std::strtok(nullptr, ",")) pts.push_back(std::atoi(t));
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    std::printf("device %s sm_%d%d, slot %d, %d experts\n", pr.name, pr.major, pr.minor, slot, nexp);
    std::vector<int> ex;
    for (int e = 0; e < 512 && (int)ex.size() < nexp; ++e) {
        const Expert& x = pk.expert(slot, e);
        if (x.c1 == C_MXFP4 && x.c2 == C_MXFP4 && x.bytes) ex.push_back(e);
    }
    const int NE = (int)ex.size();
    std::vector<std::vector<uint8_t>> raw(NE);
    for (int i = 0; i < NE; ++i) {
        const Expert& x = pk.expert(slot, ex[i]);
        raw[i].resize(x.bytes);
        if (!pk.pread_expert(x, raw[i].data())) { std::printf("read failed\n"); return 1; }
    }
    const int K10 = 10;
    const float CLAMP = 16.0f;
    const int TMAX = 8;
    int maxT = TMAX;
    for (int t : pts) maxT = std::max(maxT, t);
    const int npmax = maxT * K10;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<__nv_bfloat16> z((size_t)maxT * 768);
    for (auto& v : z) v = __float2bfloat16(U(rng));
    __nv_bfloat16* dz;
    CK(cudaMalloc(&dz, z.size() * 2));
    CK(cudaMemcpy(dz, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
    ExpertScratch sc{};
    sc.z = dz;
    CK(cudaMalloc(&sc.aq, (size_t)npmax * 8192));
    CK(cudaMalloc(&sc.as, (size_t)npmax * 32 * 4));
    CK(cudaMalloc(&sc.y, (size_t)npmax * 768 * 4));
    CK(cudaMalloc(&sc.h, (size_t)npmax * 4096 * 4 + (size_t)maxT * 768 * 8));
    CK(cudaMalloc(&sc.a, (size_t)npmax * 4096 * 4));
    auto ids_for = [&](int T, int seed) {
        std::mt19937 r2(seed);
        std::vector<int> ids((size_t)T * K10);
        for (int t = 0; t < T; ++t) {
            std::vector<int> s;
            while ((int)s.size() < K10) { const int e = (int)(r2() % (unsigned)NE); if (std::find(s.begin(), s.end(), e) == s.end()) s.push_back(e); }
            for (int k = 0; k < K10; ++k) ids[(size_t)t * K10 + k] = s[k];
        }
        return ids;
    };
    int *d_ids, *d_pl;
    CK(cudaMalloc(&d_ids, (size_t)npmax * 4));
    CK(cudaMalloc(&d_pl, (size_t)npmax * 4));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    std::vector<std::vector<float>> yref_dec(TMAX + 1), yref_pf(pts.size()), yref_v1(pts.size());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int mode : modes) {
        std::vector<ExpDesc> tab(512, ExpDesc{nullptr, 0, 0, 0, 0});
        std::vector<std::vector<uint8_t>> sl(NE);
        std::vector<uint32_t> w2o(NE);
        std::vector<int> cc1(NE), cc2(NE);
        size_t tot = 0, tot_bytes = 0;
        int nfmt[32] = {};
        for (int i = 0; i < NE; ++i) {
            build(raw[i].data(), pk.expert(slot, ex[i]).w2off, mode, sl[i], w2o[i], cc1[i], cc2[i]);
            tot += (sl[i].size() + 255) & ~(size_t)255;
            tot_bytes += sl[i].size();
            nfmt[cc1[i]]++;
            nfmt[cc2[i]]++;
        }
        uint8_t* dbuf;
        CK(cudaMalloc(&dbuf, tot));
        size_t off = 0;
        for (int i = 0; i < NE; ++i) {
            CK(cudaMemcpy(dbuf + off, sl[i].data(), sl[i].size(), cudaMemcpyHostToDevice));
            tab[i] = ExpDesc{dbuf + off, w2o[i], (uint8_t)cc1[i], (uint8_t)cc2[i], 0};
            off += (sl[i].size() + 255) & ~(size_t)255;
        }
        g_w2_cmp = (mode == 15 || mode == 16) ? 1 : 0;
        ExpDesc* dt;
        CK(cudaMalloc(&dt, 512 * sizeof(ExpDesc)));
        CK(cudaMemcpy(dt, tab.data(), 512 * sizeof(ExpDesc), cudaMemcpyHostToDevice));
        size_t raw_bytes = 0;
        for (int i = 0; i < NE; ++i) raw_bytes += raw[i].size();
        std::printf("mode %2d: %.1f MB (%+.2f%% vs raw)  codes:", mode, tot_bytes / 1e6, 100.0 * ((double)tot_bytes / (double)raw_bytes - 1.0));
        for (int c = 0; c < 32; ++c) if (nfmt[c]) std::printf(" %d:%d", c, nfmt[c]);
        std::printf("\n");
        for (int T : {1, 2, 4, 8}) {
            const int np = T * K10;
            const auto ids = ids_for(T, 100 + T);
            CK(cudaMemcpy(d_ids, ids.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(sc.y, 0, (size_t)np * 768 * 4));
            sm86q::launch_pairs_q(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st, 0, 2);
            CK(cudaStreamSynchronize(st));
            std::vector<float> y((size_t)np * 768);
            CK(cudaMemcpy(y.data(), sc.y, y.size() * 4, cudaMemcpyDeviceToHost));
            const char* ok = "ref";
            if (yref_dec[T].empty()) yref_dec[T] = y;
            else ok = std::memcmp(y.data(), yref_dec[T].data(), y.size() * 4) == 0 ? "IDENTICAL" : "MISMATCH";
            float tm[3];
            for (int m = 0; m < 3; ++m) {
                const int it = 300;
                for (int w = 0; w < 20; ++w) sm86q::launch_pairs_q(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st, m, 2);
                CK(cudaEventRecord(e0, st));
                for (int w = 0; w < it; ++w) sm86q::launch_pairs_q(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st, m, 2);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&tm[m], e0, e1));
                tm[m] *= 1000.0f / it;
            }
            uint64_t bytes = 0;
            for (int v : ids) bytes += sl[v].size();
            std::printf("  decode T=%d np=%3d: w1+w2 %7.2f us (w1 %6.2f, w2 %6.2f)  %.0f GB/s  %s\n", T, np, tm[0], tm[1], tm[2], bytes / (tm[0] * 1e3), ok);
        }
        if (pr.major >= 7) {
            for (size_t k = 0; k < pts.size(); ++k) {
                const int T = pts[k], np = T * K10;
                const auto ids = ids_for(T, 900 + T);
                CK(cudaMemcpy(d_ids, ids.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
                set_expert_rows(T);
                g_grouped_h_on = 1;
                CK(cudaMemset(sc.y, 0, (size_t)np * 768 * 4));
                if (!launch_expert_pairs_grouped_h(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st)) { std::printf("  prefill path refused\n"); continue; }
                CK(cudaStreamSynchronize(st));
                std::vector<float> y((size_t)np * 768);
                CK(cudaMemcpy(y.data(), sc.y, y.size() * 4, cudaMemcpyDeviceToHost));
                const char* ok = "ref";
                if (yref_pf[k].empty()) yref_pf[k] = y;
                else ok = std::memcmp(y.data(), yref_pf[k].data(), y.size() * 4) == 0 ? "IDENTICAL" : "MISMATCH";
                const int it = T >= 2048 ? 10 : 40;
                for (int w = 0; w < 3; ++w) launch_expert_pairs_grouped_h(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st);
                CK(cudaEventRecord(e0, st));
                for (int w = 0; w < it; ++w) launch_expert_pairs_grouped_h(dt, d_ids, nullptr, np, K10, CLAMP, nullptr, sc, st);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                std::printf("  prefill T=%4d np=%5d: %8.1f us  %s\n", T, np, 1000.0f * ms / it, ok);
                std::vector<int> pl((size_t)np);
                for (int i = 0; i < np; ++i) pl[(size_t)i] = i;
                CK(cudaMemcpy(d_pl, pl.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(sc.y, 0, (size_t)np * 768 * 4));
                launch_expert_pairs_grouped_h(dt, d_ids, d_pl, np, K10, CLAMP, nullptr, sc, st);
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(y.data(), sc.y, y.size() * 4, cudaMemcpyDeviceToHost));
                ok = "ref";
                if (yref_v1[k].empty()) yref_v1[k] = y;
                else ok = std::memcmp(y.data(), yref_v1[k].data(), y.size() * 4) == 0 ? "IDENTICAL" : "MISMATCH";
                for (int w = 0; w < 3; ++w) launch_expert_pairs_grouped_h(dt, d_ids, d_pl, np, K10, CLAMP, nullptr, sc, st);
                CK(cudaEventRecord(e0, st));
                for (int w = 0; w < it; ++w) launch_expert_pairs_grouped_h(dt, d_ids, d_pl, np, K10, CLAMP, nullptr, sc, st);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms, e0, e1));
                std::printf("  prefill-v1 T=%4d     : %8.1f us  %s\n", T, 1000.0f * ms / it, ok);
            }
        }
        CK(cudaFree(dt));
        CK(cudaFree(dbuf));
    }
    return 0;
}
