#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
    const long E = atol(argv[2]), K = atol(argv[3]), R = atol(argv[4]), nb = K / 32;
    FILE* f = fopen(argv[1], "rb"); FILE* o = fopen(argv[5], "wb");
    std::vector<uint8_t> b((size_t)R * nb * 17), s((size_t)R * nb);
    long dead = 0, cols = 0;
    for (long e = 0; e < E; ++e) {
        if (fread(b.data(), 1, b.size(), f) != b.size()) return 1;
        std::vector<uint8_t> live(K, 0);
        for (long r = 0; r < R; ++r) for (long k = 0; k < nb; ++k) {
            const uint8_t* q = b.data() + (r * nb + k) * 17;
            s[r * nb + k] = q[0];
            for (int j = 0; j < 16; ++j) { live[k * 32 + j] |= q[1 + j] & 7; live[k * 32 + 16 + j] |= (q[1 + j] >> 4) & 7; }
        }
        fwrite(s.data(), 1, s.size(), o);
        for (long c = 0; c < K; ++c) dead += !live[c];
        cols += K;
    }
    fclose(o);
    printf("%s: dead input columns %ld of %ld = %.3f%%\n", argv[1], dead, cols, 100.0 * dead / cols);
}
