#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>
int main(int argc, char** argv) {
    const long R = 1536, K = 7168, nb = K / 32;
    std::map<int, long> zsc, nzsc;
    long zb = 0, tb = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        FILE* fw = fopen(argv[i], "rb");
        FILE* fs = fopen(argv[i + 1], "rb");
        std::vector<uint8_t> w(R * K / 2), s(R * nb);
        if (fread(w.data(), 1, w.size(), fw) != w.size() || fread(s.data(), 1, s.size(), fs) != s.size()) return 1;
        fclose(fw);
        fclose(fs);
        for (long r = 0; r < R; ++r)
            for (long b = 0; b < nb; ++b) {
                bool z = true;
                for (int j = 0; j < 16 && z; ++j) z = (w[r * (K / 2) + b * 16 + j] & 0x77) == 0;
                (z ? zsc : nzsc)[s[r * nb + b]]++;
                zb += z;
                ++tb;
            }
    }
    printf("all-zero blocks %.2f%% of %ld\nscale values of zero blocks:", 100.0 * zb / tb, tb);
    for (auto& [k, v] : zsc) printf(" %d:%ld", k, v);
    printf("\nnonzero blocks with those scale values:");
    for (auto& [k, v] : zsc) printf(" %d:%ld", k, nzsc[k]);
    printf("\nmin scale of nonzero blocks: %d\n", nzsc.begin()->first);
}
