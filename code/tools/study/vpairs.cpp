#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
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
    std::atomic<size_t> next{0};
    std::mutex mu;
    double single[2][16] = {}, adj[2][256] = {}, n[2] = {};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            double s1[2][16] = {}, a1[2][256] = {}, n1[2] = {};
            std::vector<uint8_t> buf(4u << 20);
            for (size_t j; (j = next.fetch_add(1)) < pick.size();) {
                const ncx::Expert& x = p.experts[(size_t)pick[j]];
                if (!p.pread_expert(x, buf.data())) continue;
                for (int k = 0; k < 2; ++k) {
                    const uint8_t* w = buf.data() + (k ? x.w2off : 0);
                    const int R = k ? 768 : 4096, C = k ? 4096 : 768;
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* row = w + (size_t)r * (C / 2);
                        const uint8_t* nxt = row + (C / 2);
                        for (int c = 0; c < C; ++c) {
                            const int v = m((row[c >> 1] >> (4 * (c & 1))) & 15);
                            s1[k][v] += 1;
                            if (r + 1 < R) a1[k][(v << 4) | m((nxt[c >> 1] >> (4 * (c & 1))) & 15)] += 1;
                        }
                        n1[k] += C;
                    }
                }
            }
            std::lock_guard<std::mutex> g(mu);
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 16; ++i) single[k][i] += s1[k][i];
                for (int i = 0; i < 256; ++i) adj[k][i] += a1[k][i];
                n[k] += n1[k];
            }
        });
    for (auto& t : th) t.join();
    const char* val[16] = {"0", "+0.5", "+1", "+1.5", "+2", "+3", "+4", "+6", "-0", "-0.5", "-1", "-1.5", "-2", "-3", "-4", "-6"};
    std::printf("sampled %zu experts\n", pick.size());
    for (int k = 0; k < 2; ++k) {
        double tot = 0;
        for (int i = 0; i < 256; ++i) tot += adj[k][i];
        std::vector<int> ord(256);
        for (int i = 0; i < 256; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return adj[k][a] > adj[k][b]; });
        std::printf("\nw%d (%.0f M weights; +0 and -0 counted together)\n  top VERTICAL pairs (weight, weight below): measured share of pairs | expected if independent\n", k + 1, n[k] / 1e6);
        for (int i = 0; i < 6; ++i) {
            const int a = ord[i] >> 4, b = ord[i] & 15;
            std::printf("    (%s, %s): %.3f%% | %.3f%%\n", val[a], val[b], 100 * adj[k][ord[i]] / tot, 100 * (single[k][a] / n[k]) * (single[k][b] / n[k]));
        }
        const double best = adj[k][ord[0]] / tot;
        std::printf("  one spare code for the best pair saves at most %.3f%% of the weight bits\n", 100 * best * 4.0 / 8.0);
    }
    return 0;
}
