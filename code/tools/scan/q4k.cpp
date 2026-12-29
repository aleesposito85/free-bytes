#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
static double H(const std::vector<double>& h) { double n = 0, s = 0; for (double c : h) n += c; for (double c : h) if (c > 0) s -= c / n * std::log2(c / n); return s; }
int main(int argc, char** argv) {
    std::vector<double> hsc(64), hm(64), hde(64), hme(64), hscp(64 * 64), hscmax(2);
    double blocks = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const long K = atol(argv[i + 1]), nbr = K / 256;
        FILE* f = fopen(argv[i], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> b(sz); if (fread(b.data(), 1, sz, f) != (size_t)sz) return 1; fclose(f);
        const long nb = sz / 144;
        int pde = 0, pme = 0, psc[8] = {};
        for (long k = 0; k < nb; ++k) {
            const uint8_t* q = b.data() + k * 144;
            uint16_t d, dm; memcpy(&d, q, 2); memcpy(&dm, q + 2, 2);
            const uint8_t* s = q + 4;
            int sc[8], m[8];
            for (int j = 0; j < 8; ++j) {
                if (j < 4) { sc[j] = s[j] & 63; m[j] = s[j + 4] & 63; }
                else { sc[j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
            }
            const int de = (d >> 10) & 31, me = (dm >> 10) & 31;
            const bool first = (k % nbr) == 0;
            if (!first) { hde[(de - pde + 32) & 63]++; hme[(me - pme + 32) & 63]++; }
            int mx = 0;
            for (int j = 0; j < 8; ++j) { hsc[sc[j]]++; hm[m[j]]++; if (!first) hscp[psc[j] * 64 + sc[j]]++; mx = sc[j] > mx ? sc[j] : mx; psc[j] = sc[j]; }
            hscmax[mx == 63]++;
            pde = de; pme = me; blocks++;
        }
    }
    double Hcond = 0, tot = 0;
    for (int a = 0; a < 64; ++a) { std::vector<double> r(hscp.begin() + a * 64, hscp.begin() + a * 64 + 64); double n = 0; for (double c : r) n += c; if (n) { Hcond += n * H(r); tot += n; } }
    Hcond /= tot;
    const double bits = 1 + H(hde) + 10 + 1 + H(hme) + 10 + 8 * H(hsc) + 8 * H(hm);
    printf("blocks %.0f  max sub-scale == 63 in %.1f%% of blocks\n", blocks, 100 * hscmax[1] / blocks);
    printf("H: sub-scale %.2f bits (given same slot of previous block %.2f), sub-min %.2f, d-exp delta %.2f, dmin-exp delta %.2f\n", H(hsc), Hcond, H(hm), H(hde), H(hme));
    printf("scale side-data: 128 bits/block now, entropy ~%.1f bits -> saving %.2f%% of Q4_K bytes (scales are 11.1%%)\n", bits, 100 * (128 - bits) / 1152);
}
