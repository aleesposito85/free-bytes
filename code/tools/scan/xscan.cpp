#include <cmath>
#include <cstdio>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
struct Acc { double raw_nib = 0, raw_sc = 0, v2 = 0, v3 = 0, best = 0, ent_hist[256] = {}, nsym = 0; long mats = 0, v3fail = 0, rows = 0, r1 = 0, r2 = 0, rw = 0, sp[6] = {}; };
int main() {
    std::map<std::string, Acc> A;
    char path[1024], kind[64];
    long E, R, nb;
    std::vector<uint8_t> buf;
    while (std::scanf("%1023s %ld %ld %ld %63s", path, &E, &R, &nb, kind) == 5) {
        FILE* f = std::fopen(path, "rb");
        if (!f) { std::fprintf(stderr, "missing %s\n", path); continue; }
        buf.resize((size_t)E * R * nb);
        if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fprintf(stderr, "short %s\n", path); std::fclose(f); continue; }
        std::fclose(f);
        Acc& a = A[kind];
        const long c1 = (nb + 7) / 8, c2 = (nb + 3) / 4;
        for (long e = 0; e < E; ++e) {
            const uint8_t* m = buf.data() + (size_t)e * R * nb;
            int B = 255;
            for (long i = 0; i < R * nb; ++i) B = m[i] < B ? m[i] : B;
            long nw = 0, n2 = 0, n3 = 0;
            bool fail = false;
            for (long r = 0; r < R; ++r) {
                const uint8_t* p = m + r * nb;
                int mn = 255, mx = 0;
                for (long b = 0; b < nb; ++b) { mn = p[b] < mn ? p[b] : mn; mx = p[b] > mx ? p[b] : mx; }
                for (long b = 0; b < nb; ++b) a.ent_hist[p[b] - mn]++;
                a.sp[mx - mn > 4 ? 5 : mx - mn]++;
                if (mx - mn > 3) { ++nw; ++n3; ++a.rw; continue; }
                if (mn - B > 63) fail = true;
                if (mx - mn > 1) { ++n2; ++a.r2; } else ++a.r1;
            }
            a.rows += R;
            a.nsym += (double)R * nb;
            a.raw_nib += (double)R * nb * 16;
            a.raw_sc += (double)R * nb;
            const double v2 = 2.0 * R + (double)R * c2 + (double)nw * nb;
            a.v2 += v2;
            const double v3 = fail ? v2 : 4.0 + R + (double)R * c1 + (double)n2 * c2 + (double)n3 * nb;
            if (fail) ++a.v3fail;
            a.v3 += v3;
            a.best += v3 < v2 ? v3 : v2;
            ++a.mats;
        }
    }
    for (auto& [k, a] : A) {
        double H = 0;
        for (double c : a.ent_hist) if (c > 0) H -= c / a.nsym * std::log2(c / a.nsym);
        const double tot = a.raw_nib + a.raw_sc, ent = a.nsym * H / 8 + 2.0 * a.rows;
        std::printf("%-10s mats %ld  rows: 1-bit %.1f%% 2-bit %.1f%% wide %.2f%%  v3fail %ld\n", k.c_str(), a.mats, 100.0 * a.r1 / a.rows, 100.0 * a.r2 / a.rows, 100.0 * a.rw / a.rows, a.v3fail);
        std::printf("           scales %.2f%% of bytes; saving vs raw total: v2 %.2f%%  v3 %.2f%%  best-per-matrix %.2f%%  entropy-limit %.2f%%  (H(e-rowmin)=%.3f bits)\n",
                    100 * a.raw_sc / tot, 100 * (a.raw_sc - a.v2) / tot, 100 * (a.raw_sc - a.v3) / tot, 100 * (a.raw_sc - a.best) / tot, 100 * (a.raw_sc - ent) / tot, H);
        std::printf("           spread %ld %ld %ld %ld %ld %ld\n", a.sp[0], a.sp[1], a.sp[2], a.sp[3], a.sp[4], a.sp[5]);
    }
}
