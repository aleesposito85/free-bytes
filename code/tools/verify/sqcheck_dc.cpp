#include "ncx_cpu_expert.hpp"
#include "ncx_mxsq.hpp"
#include "ncx_pack.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static constexpr uint32_t NIB = 4096u * 768u / 2u;
static uint16_t eff_flags(const ncx::Expert& o) {
    uint16_t fl = o.flags;
    if (o.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
    if (o.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
    return fl;
}
static void expand(int code, const uint8_t* sq, int R, int K, int r, uint8_t* out) {
    if (code == ncx::C_MXFP4_SQ3 || code == ncx::C_MXFP4_SQD3 || code == ncx::C_MXFP4_SQC3) ncx::mxs3_expand_rows(sq, R, K, r, 1, out);
    else ncx::mxsq_expand_rows(sq, R, K, r, 1, out);
}
static bool check_mat(int code, const uint8_t* raw, const uint8_t* m, int R, int K) {
    const int nb = K / 32;
    std::vector<uint8_t> e((size_t)nb);
    if (code == ncx::C_MXFP4_SQD || code == ncx::C_MXFP4_SQD3) {
        const uint64_t* bm = reinterpret_cast<const uint64_t*>(m);
        int nl = 0;
        for (int w = 0; w < 64; ++w) nl += __builtin_popcountll(bm[w]);
        int s = 0;
        for (int r = 0; r < R; ++r) {
            if (!((bm[r >> 6] >> (r & 63)) & 1ull)) continue;
            if (std::memcmp(m + ncx::MXD_MAP + (size_t)s * 384, raw + (size_t)r * 384, 384)) return false;
            expand(code, m + ncx::MXD_MAP + (size_t)nl * 384, nl, K, s, e.data());
            if (std::memcmp(e.data(), raw + NIB + (size_t)r * nb, (size_t)nb)) return false;
            ++s;
        }
        return true;
    }
    if (code == ncx::C_MXFP4_SQC || code == ncx::C_MXFP4_SQC3) {
        uint32_t rb;
        std::memcpy(&rb, m + 4, 4);
        const uint8_t* sq = m + ncx::mxc_hdr((uint32_t)K) + (size_t)R * rb;
        const uint64_t* bm = reinterpret_cast<const uint64_t*>(m + 64);
        std::vector<uint8_t> row((size_t)K / 2);
        for (int r = 0; r < R; ++r) {
            ncx::mxc_expand_rows(m, K, r, 1, row.data());
            const uint8_t* rr = raw + (size_t)r * (K / 2);
            for (int c = 0; c < K; ++c) {
                const int a = (rr[c >> 1] >> (4 * (c & 1))) & 15, b = (row[c >> 1] >> (4 * (c & 1))) & 15;
                const bool live = (bm[c >> 6] >> (c & 63)) & 1ull;
                if (live ? a != b : (b != 0 || (a & 7) != 0)) return false;
            }
            expand(code, sq, R, K, r, e.data());
            if (std::memcmp(e.data(), raw + (size_t)R * K / 2 + (size_t)r * nb, (size_t)nb)) return false;
        }
        return true;
    }
    if (std::memcmp(m, raw, (size_t)R * K / 2)) return false;
    for (int r = 0; r < R; ++r) {
        expand(code, m + (size_t)R * K / 2, R, K, r, e.data());
        if (std::memcmp(e.data(), raw + (size_t)R * K / 2 + (size_t)r * nb, (size_t)nb)) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 3 || !p.open(argv[1], err)) return 1;
    const int mode = std::atoi(argv[2]);
    const std::vector<ncx::Expert> orig = p.experts;
    uint64_t before = 0, after = 0;
    for (auto& x : p.experts) before += x.bytes;
    if (!p.squeeze_mx(8, mode, err)) return 1;
    for (auto& x : p.experts) after += x.bytes;
    std::atomic<size_t> next{0};
    std::atomic<long> n{0}, bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> raw(4u << 20), nw(4u << 20);
            for (size_t i; (i = next.fetch_add(1)) < p.experts.size();) {
                const ncx::Expert& x = p.experts[i];
                if (!x.sq) continue;
                ++n;
                bool ok = p.pread_expert(orig[i], raw.data()) && p.pread_expert(x, nw.data());
                if (ok && (x.sq & 1)) ok = check_mat(x.c1, raw.data(), nw.data(), 4096, 768);
                else if (ok) ok = !std::memcmp(raw.data(), nw.data(), orig[i].w2off);
                if (ok && (x.sq & 2)) ok = check_mat(x.c2, raw.data() + orig[i].w2off, nw.data() + x.w2off, 768, 4096);
                if (!ok && bad++ < 5) std::printf("MISMATCH expert %zu (c1 %d c2 %d)\n", i, x.c1, x.c2);
            }
        });
    for (auto& t : th) t.join();
    std::printf("mode %d: %ld converted experts, %ld mismatches; experts %.0f -> %.0f MB (%.2f%%)\n", mode, n.load(), bad.load(), before / 1e6, after / 1e6,
                100.0 * ((double)after / before - 1));
    ncx::NcxCpuExpertPool pool(8, p.e8p);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> z(4 * 768), yr(4 * 768), ys(4 * 768);
    std::vector<uint8_t> rb(4u << 20), sb(4u << 20);
    for (const char* isa : {"avx2", "scalar"}) {
        if (!pool.force_isa(isa)) continue;
        long runs = 0, diff = 0, k = 0;
        const int stride = std::strcmp(isa, "scalar") ? 9 : 150;
        for (size_t i = 0; i < p.experts.size(); ++i) {
            const ncx::Expert& x = p.experts[i];
            if (!x.sq || (k++ % stride)) continue;
            const ncx::Expert& o = orig[i];
            p.pread_expert(o, rb.data());
            p.pread_expert(x, sb.data());
            for (auto& v : z) v = nd(rng);
            for (int M : {1, 3}) {
                ncx::NcxCpuExpertJob jr[4], js[4];
                for (int m = 0; m < M; ++m) {
                    jr[m] = ncx::NcxCpuExpertJob{rb.data(), o.w2off, o.c1, o.c2, eff_flags(o), z.data() + m * 768, nullptr, yr.data() + m * 768};
                    js[m] = ncx::NcxCpuExpertJob{sb.data(), x.w2off, x.c1, x.c2, eff_flags(o), z.data() + m * 768, nullptr, ys.data() + m * 768};
                }
                pool.run(jr, M);
                pool.run(js, M);
                ++runs;
                if (std::memcmp(yr.data(), ys.data(), sizeof(float) * 768 * M) && diff++ < 5) std::printf("%s: output differs, expert %zu M=%d\n", isa, i, M);
            }
        }
        std::printf("%s kernels: %ld runs, %ld bit differences\n", isa, runs, diff);
    }
    return bad.load() ? 2 : 0;
}
