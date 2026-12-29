#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

static inline int m(int v) { return v == 8 ? 0 : v; }

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    std::vector<int> pick;
    for (size_t i = 0; i < p.experts.size(); i += 16)
        if (p.experts[i].c1 == ncx::C_MXFP4 && p.experts[i].c2 == ncx::C_MXFP4) pick.push_back((int)i);
    std::vector<std::vector<uint8_t>> rows[2];
    for (int k = 0; k < 2; ++k) rows[k].reserve(pick.size());
    std::mutex mu;
    double adj[2][256] = {};
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&]() {
                std::vector<uint8_t> buf(4u << 20);
                double a1[2][256] = {};
                std::vector<std::vector<uint8_t>> mine[2];
                for (size_t j; (j = next.fetch_add(1)) < pick.size();) {
                    const ncx::Expert& x = p.experts[(size_t)pick[j]];
                    if (!p.pread_expert(x, buf.data())) continue;
                    for (int k = 0; k < 2; ++k) {
                        const uint8_t* w = buf.data() + (k ? x.w2off : 0);
                        const int R = k ? 768 : 4096, C = k ? 4096 : 768;
                        std::vector<uint8_t> v((size_t)R * C);
                        for (size_t q = 0; q < (size_t)R * C; ++q) v[q] = (uint8_t)m((w[q >> 1] >> (4 * (q & 1))) & 15);
                        for (int r = 0; r < R; ++r)
                            for (int c = 1; c < C; ++c) a1[k][(v[(size_t)r * C + c - 1] << 4) | v[(size_t)r * C + c]] += 1;
                        mine[k].push_back(std::move(v));
                    }
                }
                std::lock_guard<std::mutex> g(mu);
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 256; ++i) adj[k][i] += a1[k][i];
                    for (auto& v : mine[k]) rows[k].push_back(std::move(v));
                }
            });
        for (auto& t : th) t.join();
    }
    for (int k = 0; k < 2; ++k) {
        const int R = k ? 768 : 4096, C = k ? 4096 : 768;
        std::vector<int> ord;
        for (int i = 0; i < 256; ++i)
            if ((i >> 4) != 8 && (i & 15) != 8) ord.push_back(i);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return adj[k][a] > adj[k][b]; });
        double tot = 0;
        for (int i = 0; i < 256; ++i) tot += adj[k][i];
        std::printf("\nw%d:\n", k + 1);
        for (int bits : {4, 5, 6, 7, 8}) {
            const int npair = (1 << bits) - 15;
            const int use = std::min(npair, (int)ord.size());
            bool in[256] = {};
            double cover = 0;
            for (int i = 0; i < use; ++i) { in[ord[i]] = true; cover += adj[k][ord[i]]; }
            double codes = 0, weights = 0, paired = 0;
            for (auto& v : rows[k])
                for (int r = 0; r < R; ++r) {
                    const uint8_t* row = v.data() + (size_t)r * C;
                    for (int c = 0; c < C;) {
                        if (c + 1 < C && in[(row[c] << 4) | row[c + 1]]) { c += 2; paired += 2; }
                        else ++c;
                        codes += 1;
                    }
                    weights += C;
                }
            const double bpw = bits * codes / weights;
            std::printf("  %d-bit codes: %3d pair codes, they cover %.1f%% of adjacent pairs; greedy coding pairs %.1f%% of weights -> %.3f bits/weight (%+.1f%% vs 4)\n",
                        bits, use, 100 * cover / tot, 100 * paired / weights, bpw, 100 * (bpw / 4 - 1));
        }
    }
    return 0;
}
