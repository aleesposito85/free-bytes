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
    for (size_t i = 0; i < p.experts.size(); i += 32)
        if (p.experts[i].c1 == ncx::C_MXFP4 && p.experts[i].c2 == ncx::C_MXFP4) pick.push_back((int)i);
    std::vector<std::vector<uint8_t>> mats[2];
    std::vector<double> cnt[2][5];
    for (int k = 0; k < 2; ++k)
        for (int n = 2; n <= 4; ++n) cnt[k][n].assign((size_t)1 << (4 * n), 0.0);
    std::mutex mu;
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&]() {
                std::vector<uint8_t> buf(4u << 20);
                std::vector<double> c1[2][5];
                for (int k = 0; k < 2; ++k)
                    for (int n = 2; n <= 4; ++n) c1[k][n].assign((size_t)1 << (4 * n), 0.0);
                std::vector<std::vector<uint8_t>> mine[2];
                for (size_t j; (j = next.fetch_add(1)) < pick.size();) {
                    const ncx::Expert& x = p.experts[(size_t)pick[j]];
                    if (!p.pread_expert(x, buf.data())) continue;
                    for (int k = 0; k < 2; ++k) {
                        const uint8_t* w = buf.data() + (k ? x.w2off : 0);
                        const int R = k ? 768 : 4096, C = k ? 4096 : 768;
                        std::vector<uint8_t> v((size_t)R * C);
                        for (size_t q = 0; q < v.size(); ++q) v[q] = (uint8_t)m((w[q >> 1] >> (4 * (q & 1))) & 15);
                        for (int r = 0; r < R; ++r) {
                            const uint8_t* row = v.data() + (size_t)r * C;
                            for (int c = 0; c < C; ++c)
                                for (int n = 2; n <= 4 && c + n <= C; ++n) {
                                    uint32_t key = 0;
                                    for (int i = 0; i < n; ++i) key = (key << 4) | row[c + i];
                                    c1[k][n][key] += 1;
                                }
                        }
                        mine[k].push_back(std::move(v));
                    }
                }
                std::lock_guard<std::mutex> g(mu);
                for (int k = 0; k < 2; ++k) {
                    for (int n = 2; n <= 4; ++n)
                        for (size_t i = 0; i < cnt[k][n].size(); ++i) cnt[k][n][i] += c1[k][n][i];
                    for (auto& v : mine[k]) mats[k].push_back(std::move(v));
                }
            });
        for (auto& t : th) t.join();
    }
    const char* val[16] = {"0", "+.5", "+1", "+1.5", "+2", "+3", "+4", "+6", "?", "-.5", "-1", "-1.5", "-2", "-3", "-4", "-6"};
    std::printf("sampled %zu experts (every 32nd record); +0 and -0 merged\n", pick.size());
    for (int k = 0; k < 2; ++k) {
        const int R = k ? 768 : 4096, C = k ? 4096 : 768;
        struct Cand { int n; uint32_t key; double score; };
        std::vector<Cand> cands;
        for (int n = 2; n <= 4; ++n)
            for (size_t i = 0; i < cnt[k][n].size(); ++i)
                if (cnt[k][n][i] > 0) cands.push_back({n, (uint32_t)i, cnt[k][n][i] * (n - 1)});
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        std::printf("\nw%d:\n", k + 1);
        for (int mode = 0; mode < 2; ++mode)
            for (int bits : {5, 6, 7, 8}) {
                const int K = (1 << bits) - 15;
                std::vector<std::vector<char>> sel(5);
                for (int n = 2; n <= 4; ++n) sel[n].assign((size_t)1 << (4 * n), 0);
                int used = 0, perlen[5] = {};
                std::vector<Cand> chosen;
                for (const Cand& c : cands) {
                    if (used >= K) break;
                    if (mode == 0 && c.n != 2) continue;
                    sel[c.n][c.key] = 1;
                    ++perlen[c.n];
                    ++used;
                    chosen.push_back(c);
                }
                double codes = 0, weights = 0, inpat = 0;
                for (auto& v : mats[k])
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* row = v.data() + (size_t)r * C;
                        for (int c = 0; c < C;) {
                            int took = 1;
                            for (int n = 4; n >= 2; --n) {
                                if (c + n > C) continue;
                                uint32_t key = 0;
                                for (int i = 0; i < n; ++i) key = (key << 4) | row[c + i];
                                if (sel[n][key]) { took = n; break; }
                            }
                            if (took > 1) inpat += took;
                            c += took;
                            codes += 1;
                        }
                        weights += C;
                    }
                const double bpw = bits * codes / weights;
                std::printf("  %s, %d-bit codes, %3d patterns (2:%d 3:%d 4:%d): %.1f%% of weights inside patterns -> %.3f bits/weight (%+.1f%% vs 4)\n",
                            mode ? "pairs+triples+quads" : "pairs only         ", bits, used, perlen[2], perlen[3], perlen[4], 100 * inpat / weights, bpw, 100 * (bpw / 4 - 1));
                if (mode == 1 && bits == 5) {
                    std::printf("    the 17 chosen:");
                    for (const Cand& c : chosen) {
                        std::printf(" (");
                        for (int i = c.n - 1; i >= 0; --i) std::printf("%s%s", val[(c.key >> (4 * i)) & 15], i ? "," : "");
                        std::printf(")");
                    }
                    std::printf("\n");
                }
            }
    }
    return 0;
}
