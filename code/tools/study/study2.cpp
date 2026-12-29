#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

static double H16(const int* c, int n) {
    double h = 0;
    for (int i = 0; i < 16; ++i)
        if (c[i]) h -= (double)c[i] / n * std::log2((double)c[i] / n);
    return h;
}

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    std::map<std::string, std::pair<double, int>> fmt;
    double trunk = 0;
    for (auto& t : p.tensors) { fmt[t.fmt].first += t.bytes; fmt[t.fmt].second++; trunk += t.bytes; }
    std::printf("trunk tensors: %zu, %.0f MB\n", p.tensors.size(), trunk / 1e6);
    for (auto& kv : fmt) std::printf("  %-8s %5d tensors %8.1f MB\n", kv.first.c_str(), kv.second.second, kv.second.first / 1e6);
    std::vector<std::pair<double, std::string>> big;
    for (auto& t : p.tensors) big.push_back({(double)t.bytes, t.name + " " + t.fmt});
    std::sort(big.rbegin(), big.rend());
    for (int i = 0; i < 6 && i < (int)big.size(); ++i) std::printf("  largest: %s %.1f MB\n", big[i].second.c_str(), big[i].first / 1e6);

    std::vector<int> pick;
    for (size_t i = 0; i < p.experts.size(); i += 8)
        if (p.experts[i].c1 == ncx::C_MXFP4 && p.experts[i].c2 == ncx::C_MXFP4) pick.push_back((int)i);
    std::atomic<size_t> next{0};
    std::mutex mu;
    double z1r = 0, z1c = 0, z2r = 0, z2c = 0, nexp = 0, deadblk = 0, h1c = 0, h2c = 0, h1 = 0, h2 = 0;
    double cls2[5] = {}, cls1[5] = {};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> buf(4u << 20);
            double a1r = 0, a1c = 0, a2r = 0, a2c = 0, ne = 0, db = 0, ah1c = 0, ah2c = 0, ah1 = 0, ah2 = 0, c2[5] = {}, c1[5] = {};
            std::vector<int> colc(4096 * 16);
            for (size_t j; (j = next.fetch_add(1)) < pick.size();) {
                const ncx::Expert& x = p.experts[(size_t)pick[j]];
                if (!p.pread_expert(x, buf.data())) continue;
                ne += 1;
                for (int k = 0; k < 2; ++k) {
                    const uint8_t* w = buf.data() + (k ? x.w2off : 0);
                    const int R = k ? 768 : 4096, C = k ? 4096 : 768;
                    std::fill(colc.begin(), colc.begin() + (size_t)C * 16, 0);
                    int glob[16] = {};
                    double zr = 0;
                    for (int r = 0; r < R; ++r) {
                        bool rowzero = true;
                        for (int c = 0; c < C; ++c) {
                            int v = (w[(size_t)r * (C / 2) + c / 2] >> (4 * (c & 1))) & 15;
                            if (v == 8) v = 0;
                            colc[(size_t)c * 16 + v]++;
                            glob[v]++;
                            rowzero &= v == 0;
                        }
                        zr += rowzero;
                    }
                    double zc = 0, hc = 0;
                    int deadcol[4096];
                    for (int c = 0; c < C; ++c) {
                        const int* cc = &colc[(size_t)c * 16];
                        deadcol[c] = cc[0] == R;
                        zc += deadcol[c];
                        hc += H16(cc, R);
                        int mx = 0;
                        for (int v = 1; v < 16; ++v)
                            if (cc[v]) mx = std::max(mx, v & 7);
                        const int cl = mx == 0 ? 0 : (mx <= 1 ? 1 : (mx <= 3 ? 2 : (mx <= 5 ? 3 : 4)));
                        (k ? c2 : c1)[cl] += 1;
                    }
                    const double hg = H16(glob, R * C);
                    if (k) {
                        a2r += zr; a2c += zc; ah2c += hc / C; ah2 += hg;
                        for (int b = 0; b < 128; ++b) {
                            bool all = true;
                            for (int q = 0; q < 32 && all; ++q) all = deadcol[b * 32 + q];
                            db += all;
                        }
                    } else {
                        a1r += zr; a1c += zc; ah1c += hc / C; ah1 += hg;
                    }
                }
            }
            std::lock_guard<std::mutex> g(mu);
            z1r += a1r; z1c += a1c; z2r += a2r; z2c += a2c; nexp += ne; deadblk += db; h1c += ah1c; h2c += ah2c; h1 += ah1; h2 += ah2;
            for (int i = 0; i < 5; ++i) { cls2[i] += c2[i]; cls1[i] += c1[i]; }
        });
    for (auto& t : th) t.join();
    std::printf("\nexperts sampled: %.0f (every 8th record, both matrices MXFP4)\n", nexp);
    std::printf("w1 [4096 neurons x 768 inputs]: all-zero rows %.2f per expert, all-zero columns (ignored inputs) %.2f per expert\n", z1r / nexp, z1c / nexp);
    std::printf("w2 [768 outputs x 4096 neurons]: all-zero rows (never-written outputs) %.2f per expert, all-zero columns (dead neurons) %.1f per expert\n", z2r / nexp, z2c / nexp);
    std::printf("w2 32-neuron blocks entirely dead: %.2f per expert (of 128)\n", deadblk / nexp);
    const char* cn[5] = {"all 0", "max |v| 0.5", "max 1.5", "max 3", "max 6 (needs 4 bits)"};
    for (int k = 0; k < 2; ++k) {
        double* cl = k ? cls2 : cls1;
        double tot = 0;
        for (int i = 0; i < 5; ++i) tot += cl[i];
        std::printf("w%d columns by largest |value| (scale units):", k + 1);
        for (int i = 0; i < 5; ++i) std::printf(" %s %.3f%%;", cn[i], 100 * cl[i] / tot);
        std::printf("\n");
    }
    std::printf("H(code) per expert matrix: w1 %.4f, w2 %.4f bits; H(code | column) within each expert (plug-in): w1 %.4f, w2 %.4f bits\n", h1 / nexp, h2 / nexp, h1c / nexp, h2c / nexp);
    return 0;
}
