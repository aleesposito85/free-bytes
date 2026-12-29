#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::map<int, long> h[2];
    long mx[2] = {0, 0}, n255 = 0, nmat[2] = {0, 0};
    auto work = [&]() {
        std::vector<uint8_t> s(4096 * 24);
        std::map<int, long> l[2];
        long a[2] = {0, 0}, z = 0, nm[2] = {0, 0};
        for (;;) {
            const size_t i = next++;
            if (i >= p.experts.size()) break;
            const ncx::Expert& x = p.experts[i];
            for (int m = 0; m < 2; ++m) {
                if ((m ? x.c2 : x.c1) != ncx::C_MXFP4) continue;
                const int R = m ? 768 : 4096, K = m ? 4096 : 768, nb = K / 32;
                const uint64_t off = (m ? x.w2_file_off : x.off) + (uint64_t)R * K / 2;
                if (!p.pread_all(s.data(), off, (uint64_t)R * nb)) { std::fprintf(stderr, "read fail\n"); std::exit(2); }
                int wide = 0;
                for (int r = 0; r < R; ++r) {
                    int mn = 255, mv = 0;
                    for (int b = 0; b < nb; ++b) { const int e = s[(size_t)r * nb + b]; mn = std::min(mn, e); mv = std::max(mv, e); z += e == 255; }
                    wide += (mv - mn > 3);
                }
                l[m][wide]++;
                a[m] = std::max<long>(a[m], wide);
                nm[m]++;
            }
        }
        std::lock_guard<std::mutex> g(mu);
        for (int m = 0; m < 2; ++m) { for (auto& kv : l[m]) h[m][kv.first] += kv.second; mx[m] = std::max(mx[m], a[m]); nmat[m] += nm[m]; }
        n255 += z;
    };
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t) th.emplace_back(work);
    for (auto& t : th) t.join();
    for (int m = 0; m < 2; ++m) {
        std::printf("w%d: %ld MXFP4 matrices, max wide rows %ld, hist:", m + 1, nmat[m], mx[m]);
        for (auto& kv : h[m]) std::printf(" %d:%ld", kv.first, kv.second);
        std::printf("\n");
    }
    std::printf("scale bytes == 255: %ld\n", n255);
    return 0;
}
