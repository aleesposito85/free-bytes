#include "ncx_pack.hpp"
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
    ncx::Pack p; std::string err;
    if (argc < 3 || !p.open(argv[1], err)) { printf("open %s\n", err.c_str()); return 1; }
    const int L = (int)(p.experts.size() / p.n_experts), E = p.n_experts;
    std::vector<int> dead((size_t)L * E, -1);
    std::vector<std::atomic<long>> sp(2 * 6);
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 16; ++t) th.emplace_back([&]() {
        std::vector<uint8_t> b(4u << 20);
        for (size_t i; (i = next.fetch_add(1)) < p.experts.size();) {
            const ncx::Expert& x = p.experts[i];
            if (x.c1 != ncx::C_MXFP4 || x.c2 != ncx::C_MXFP4 || !p.pread_expert(x, b.data())) continue;
            const uint8_t* w2 = b.data() + x.w2off;
            std::vector<uint8_t> live(4096, 0);
            for (int r = 0; r < 768; ++r) for (int c = 0; c < 2048; ++c) { const uint8_t v = w2[(size_t)r * 2048 + c]; live[2 * c] |= v & 7; live[2 * c + 1] |= (v >> 4) & 7; }
            int d = 0; for (int c = 0; c < 4096; ++c) d += !live[c];
            dead[i] = d;
            for (int m = 0; m < 2; ++m) {
                const int R = m ? 768 : 4096, nb = m ? 128 : 24;
                const uint8_t* s = (m ? w2 : b.data()) + (size_t)R * nb * 16;
                for (int r = 0; r < R; ++r) {
                    int mn = 255, mx = 0;
                    for (int k = 0; k < nb; ++k) { mn = s[r * nb + k] < mn ? s[r * nb + k] : mn; mx = s[r * nb + k] > mx ? s[r * nb + k] : mx; }
                    sp[m * 6 + (mx - mn > 4 ? 5 : mx - mn)]++;
                }
            }
        }
    });
    for (auto& t : th) t.join();
    FILE* f = fopen(argv[2], "w");
    fprintf(f, "{\"L\":%d,\"E\":%d,\"dead\":[", L, E);
    for (size_t i = 0; i < dead.size(); ++i) fprintf(f, "%s%d", i ? "," : "", dead[i]);
    fprintf(f, "],\"spread_w1\":[%ld,%ld,%ld,%ld,%ld,%ld],\"spread_w2\":[%ld,%ld,%ld,%ld,%ld,%ld]}\n", sp[0].load(), sp[1].load(), sp[2].load(), sp[3].load(), sp[4].load(), sp[5].load(), sp[6].load(), sp[7].load(), sp[8].load(), sp[9].load(), sp[10].load(), sp[11].load());
    fclose(f);
    long nd = 0, ne = 0, tot = 0; for (int d : dead) if (d >= 0) { nd += d; ++ne; tot += 4096; }
    printf("%s: %d layers x %d experts, MX experts %ld, dead %ld of %ld = %.3f%%\n", argv[1], L, E, ne, nd, tot, 100.0 * nd / tot);
}
