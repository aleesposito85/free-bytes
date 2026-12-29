#include <cstdio>
#include <cstdint>
#include <vector>
int main(int argc, char** argv) {
    long R = atol(argv[1]), K = atol(argv[2]), dead = 0, cols = 0, n = 0;
    for (int i = 3; i < argc; ++i) {
        FILE* f = fopen(argv[i], "rb");
        std::vector<uint8_t> b((size_t)R * K / 2);
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        long E = sz / (long)b.size();
        for (long e = 0; e < E; ++e) {
            if (fread(b.data(), 1, b.size(), f) != b.size()) break;
            std::vector<uint8_t> live(K, 0);
            for (long r = 0; r < R; ++r) for (long c = 0; c < K / 2; ++c) { uint8_t v = b[r * (K / 2) + c]; live[2 * c] |= v & 7; live[2 * c + 1] |= (v >> 4) & 7; }
            for (long c = 0; c < K; ++c) dead += !live[c];
            cols += K; ++n;
        }
        fclose(f);
    }
    printf("experts %ld  dead neurons %ld of %ld = %.3f%%\n", n, dead, cols, 100.0 * dead / cols);
}
