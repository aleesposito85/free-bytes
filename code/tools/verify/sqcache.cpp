#include "ncx_pack.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace ncx;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: sqcache <pack> <mode>\n"); return 1; }
    const int mode = std::atoi(argv[2]);
    std::vector<Expert> runs[2];
    for (int r = 0; r < 2; ++r) {
        Pack p;
        std::string err;
        if (!p.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 1; }
        const double t = now();
        if (!p.squeeze_mx(8, mode, err)) { std::printf("squeeze: %s\n", err.c_str()); return 1; }
        std::printf("run %d: %.1f s, squeezed=%d\n", r, now() - t, (int)p.mx_squeezed);
        runs[r] = p.experts;
    }
    size_t diff = 0;
    for (size_t i = 0; i < runs[0].size(); ++i) {
        const Expert &a = runs[0][i], &b = runs[1][i];
        if (a.c1 != b.c1 || a.c2 != b.c2 || a.bytes != b.bytes || a.w2off != b.w2off || a.sq != b.sq || a.fbytes != b.fbytes || a.fw2off != b.fw2off ||
            a.w1_raw_bytes != b.w1_raw_bytes || a.w2_raw_bytes != b.w2_raw_bytes)
            ++diff;
    }
    std::printf("experts %zu, differing after cache load: %zu\n", runs[0].size(), diff);
    return diff != 0;
}
