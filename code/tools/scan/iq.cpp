#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
static double H(const std::vector<double>& h) { double n = 0, s = 0; for (double c : h) n += c; for (double c : h) if (c > 0) s -= c / n * std::log2(c / n); return s; }
struct A { std::vector<double> sc = std::vector<double>(16), de = std::vector<double>(64), scp = std::vector<double>(256); double blocks = 0, bytes = 0; };
int main() {
    std::map<int, A> M; char fn[512]; int typ; long K;
    while (scanf("%511s %d %ld", fn, &typ, &K) == 3) {
        const int bs = typ == 16 ? 66 : typ == 17 ? 74 : typ == 22 ? 82 : 98, ns = (typ == 17 || typ == 22) ? 16 : 8, nbr = K / 256;
        FILE* f = fopen(fn, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> b(sz); if (fread(b.data(), 1, sz, f) != (size_t)sz) return 1; fclose(f);
        A& a = M[typ]; a.bytes += sz;
        int pde = 0;
        for (long k = 0; k < sz / bs; ++k) {
            const uint8_t* q = b.data() + k * bs;
            uint16_t d; memcpy(&d, q, 2);
            int s[16];
            if (typ == 17 || typ == 22) { const uint8_t* sc = q + bs - 8; for (int j = 0; j < 8; ++j) { s[2 * j] = sc[j] & 15; s[2 * j + 1] = sc[j] >> 4; } }
            else if (typ == 16) { for (int j = 0; j < 8; ++j) { uint32_t w; memcpy(&w, q + 2 + 8 * j + 4, 4); s[j] = w >> 28; } }
            else { for (int j = 0; j < 8; ++j) { uint32_t w; memcpy(&w, q + 2 + 64 + 4 * j, 4); s[j] = w >> 28; } }
            const int de = (d >> 10) & 31;
            if (k % nbr) a.de[(de - pde + 32) & 63]++;
            for (int j = 0; j < ns; ++j) { a.sc[s[j]]++; if (j) a.scp[s[j - 1] * 16 + s[j]]++; }
            pde = de; a.blocks++;
        }
    }
    const char* nm[] = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "", "", "", "IQ2_S"};
    double save = 0, tb = 0;
    for (auto& [t, a] : M) {
        const int bs = t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : 98, ns = (t == 17 || t == 22) ? 16 : 8;
        double hc = 0, n = 0; for (int x = 0; x < 16; ++x) { std::vector<double> r(a.scp.begin() + 16 * x, a.scp.begin() + 16 * x + 16); double m = 0; for (double c : r) m += c; if (m) { hc += m * H(r); n += m; } }
        hc /= n;
        const double now = 16 + 4.0 * ns, est = 1 + H(a.de) + 10 + ns * std::min(H(a.sc), hc);
        printf("%-8s %.2f GB sampled  side-data %.1f%%  H(subscale) %.2f bits (given previous %.2f), d-exp delta %.2f -> %.1f of %.0f bits/block, saving %.2f%%\n",
               nm[t], a.bytes / 1e9, 100 * now / (8 * bs), H(a.sc), hc, H(a.de), est, now, 100 * (now - est) / (8 * bs));
        save += a.blocks * (now - est) / 8; tb += a.bytes;
    }
    printf("weighted over sampled IQ tensors: saving %.2f%%\n", 100 * save / tb);
}
