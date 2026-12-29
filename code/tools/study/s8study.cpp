#include "ncx_pack.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    double hist[256] = {}, gmax[9] = {}, ngroups = 0, nw = 0, sbytes = 0, dhist[256] = {}, shist[256] = {};
    double hq_by_bucket[9][256] = {};
    std::vector<uint8_t> buf;
    for (auto& t : p.tensors) {
        if (t.fmt != "S8_K") continue;
        buf.resize(t.bytes);
        if (!p.pread_all(buf.data(), t.off, t.bytes)) return 2;
        sbytes += t.bytes;
        const bool emb = t.name.find("tok_embeddings") != std::string::npos;
        for (size_t o = 0; o + 262 <= t.bytes; o += 262) {
            const uint8_t* sb = buf.data() + o;
            for (int g = 0; g < 4; ++g) {
                const int8_t* q = reinterpret_cast<const int8_t*>(sb + 6 + 64 * g);
                int mx = 0;
                for (int i = 0; i < 64; ++i) mx = std::max(mx, std::abs((int)q[i]));
                int bk = 0;
                while ((1 << bk) <= mx && bk < 8) ++bk;
                if (!emb) {
                    gmax[bk] += 1;
                    ngroups += 1;
                    shist[sb[2 + g]] += 1;
                    for (int i = 0; i < 64; ++i) { hist[(uint8_t)q[i]] += 1; hq_by_bucket[bk][(uint8_t)q[i]] += 1; }
                    nw += 64;
                }
            }
            if (!emb) dhist[sb[1]] += 1;
        }
    }
    auto H = [](const double* c, int n) { double t = 0, h = 0; for (int i = 0; i < n; ++i) t += c[i]; for (int i = 0; i < n; ++i) if (c[i] > 0) h -= c[i] / t * std::log2(c[i] / t); return h; };
    std::printf("S8_K tensors: %.0f MB total; stats below exclude tok_embeddings (host-side lookup)\n", sbytes / 1e6);
    std::printf("H(q) = %.3f bits per int8 value (stored: 8)\n", H(hist, 256));
    std::printf("64-value groups by max|q| (bits needed incl. sign):");
    for (int b = 0; b <= 8; ++b) std::printf(" %d:%.2f%%", b + 1, 100 * gmax[b] / ngroups);
    double hc = 0;
    for (int b = 0; b <= 8; ++b) { double n = 0; for (int i = 0; i < 256; ++i) n += hq_by_bucket[b][i]; if (n) hc += n * H(hq_by_bucket[b], 256); }
    std::printf("\nH(q | group's bit-width class) = %.3f bits\n", hc / nw);
    std::printf("H(sub-scale byte) = %.3f bits; H(fp16 high byte) = %.3f bits\n", H(shist, 256), H(dhist, 256));
    double q127 = hist[127] + hist[129], qpm = 0;
    for (int i = 0; i < 256; ++i) qpm += hist[i];
    std::printf("share of values at +-127: %.4f%%, +-126..127: %.4f%%\n", 100 * q127 / qpm, 100 * (q127 + hist[126] + hist[130]) / qpm);
    return 0;
}
