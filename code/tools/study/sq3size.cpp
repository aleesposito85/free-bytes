#include "ncx_mxsq.hpp"
#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

static uint32_t v3_bytes(const uint8_t* s, int R, int K, bool* ok) {
    const int nb = K / 32;
    int B = 255;
    for (int r = 0; r < R; ++r) for (int b = 0; b < nb; ++b) B = std::min(B, (int)s[(size_t)r * nb + b]);
    uint32_t n2 = 0, n3 = 0;
    *ok = true;
    for (int r = 0; r < R; ++r) {
        int mn = 255, mx = 0;
        for (int b = 0; b < nb; ++b) { mn = std::min(mn, (int)s[(size_t)r * nb + b]); mx = std::max(mx, (int)s[(size_t)r * nb + b]); }
        if (mx - mn > 3) ++n3;
        else {
            if (mn - B > 63) *ok = false;
            if (mx - mn > 1) ++n2;
        }
    }
    if (n2 > 65535 || n3 > 65535) *ok = false;
    return (4u + (uint32_t)R + (uint32_t)R * (nb / 8) + n2 * (nb / 4) + n3 * nb + 63u) & ~63u;
}

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> v2[2] = {}, v3[2] = {}, nm[2] = {}, bad{0}, nib{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> s(4096 * 24);
            for (size_t i; (i = next.fetch_add(1)) < p.experts.size();) {
                const ncx::Expert& x = p.experts[i];
                for (int k = 0; k < 2; ++k) {
                    if ((k ? x.c2 : x.c1) != ncx::C_MXFP4) continue;
                    const int R = k ? 768 : 4096, K = k ? 4096 : 768;
                    p.pread_all(s.data(), x.off + (k ? x.w2off : 0) + (uint64_t)R * K / 2, (uint64_t)R * K / 32);
                    bool ok;
                    const uint32_t b3 = v3_bytes(s.data(), R, K, &ok);
                    const uint32_t b2 = ncx::mxsq_scale_bytes(R, K, ncx::mxsq_count_wide(s.data(), R, K));
                    v2[k] += b2;
                    v3[k] += ok ? std::min(b3, b2) : b2;
                    bad += !ok;
                    nm[k]++;
                    nib += (uint64_t)R * K / 2;
                }
            }
        });
    for (auto& t : th) t.join();
    for (int k = 0; k < 2; ++k)
        std::printf("w%d: %llu matrices, scale bytes v2 %.1f MB -> v3 %.1f MB (saves %.1f MB)\n", k + 1, (unsigned long long)nm[k].load(), v2[k] / 1e6, v3[k] / 1e6, (v2[k] - v3[k]) / 1e6);
    const double sav = (double)(v2[0] + v2[1] - v3[0] - v3[1]);
    std::printf("total saving %.0f MB = %.2f%% of the squeezed experts (43,642 MB); matrices kept on v2: %llu\n", sav / 1e6, 100 * sav / 43642e6, (unsigned long long)bad.load());
    return 0;
}
