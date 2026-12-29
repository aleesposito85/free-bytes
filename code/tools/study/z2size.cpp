#include "ncx_pack.hpp"
#include "z2.hpp"
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> raw_all{0}, sq_all{0}, z2_all{0}, mx_raw[2] = {}, mx_sq[2] = {}, mx_z2[2] = {}, bad{0}, nm{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> buf(4u << 20), out;
            for (size_t i; (i = next.fetch_add(1)) < p.experts.size();) {
                const ncx::Expert& x = p.experts[i];
                raw_all += x.bytes;
                uint64_t sq = x.bytes, z = x.bytes;
                if ((x.c1 == ncx::C_MXFP4 || x.c2 == ncx::C_MXFP4) && p.pread_expert(x, buf.data())) {
                    for (int k = 0; k < 2; ++k) {
                        if ((k ? x.c2 : x.c1) != ncx::C_MXFP4) continue;
                        const int R = k ? 768 : 4096, C = k ? 4096 : 768;
                        const uint8_t* m = buf.data() + (k ? x.w2off : 0);
                        const uint64_t rawb = (uint64_t)R * C / 2 + (uint64_t)R * C / 32;
                        const z2::Layout L = z2::encode(m, R, C, out);
                        if (!z2::check(m, out.data(), L, R, C)) ++bad;
                        const uint64_t sqb = (uint64_t)R * C / 2 + L.S;
                        mx_raw[k] += rawb; mx_sq[k] += sqb; mx_z2[k] += L.total; ++nm;
                        sq = sq - rawb + sqb;
                        z = z - rawb + L.total;
                    }
                }
                sq_all += sq;
                z2_all += z;
            }
        });
    for (auto& t : th) t.join();
    const double MB = 1e6, other = 50699124736.0 - raw_all;
    std::printf("matrices %llu, round-trip failures %llu\n", (unsigned long long)nm.load(), (unsigned long long)bad.load());
    for (int k = 0; k < 2; ++k)
        std::printf("w%d MXFP4: raw %.0f MB, squeeze %.0f MB (%.2f%%), squeeze+(0,0) %.0f MB (%.2f%%; %.2f%% vs squeeze)\n", k + 1, mx_raw[k] / MB, mx_sq[k] / MB,
                    100.0 * ((double)mx_sq[k] / mx_raw[k] - 1), mx_z2[k] / MB, 100.0 * ((double)mx_z2[k] / mx_raw[k] - 1), 100.0 * ((double)mx_z2[k] / mx_sq[k] - 1));
    std::printf("experts: %.0f -> squeeze %.0f -> squeeze+(0,0) %.0f MB\n", raw_all / MB, sq_all / MB, z2_all / MB);
    std::printf("whole model: %.0f -> squeeze %.0f -> squeeze+(0,0) %.0f MB\n", (other + raw_all) / MB, (other + sq_all) / MB, (other + z2_all) / MB);
    return bad ? 2 : 0;
}
