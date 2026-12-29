#include "ncx_pack.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

static constexpr int PB = 14;
static constexpr uint32_t PM = 1u << PB;
static constexpr uint32_t RL = 1u << 23;

struct Tab {
    int n = 0;
    uint32_t f[256] = {}, c[257] = {};
    std::vector<uint8_t> lut;
};

static Tab make_tab(const double* cnt, int n) {
    Tab t;
    t.n = n;
    double tot = 0;
    for (int i = 0; i < n; ++i) tot += cnt[i];
    int64_t sum = 0, big = 0;
    for (int i = 0; i < n; ++i) {
        t.f[i] = (uint32_t)std::max<double>(1.0, std::floor(cnt[i] / tot * PM + 0.5));
        sum += t.f[i];
        if (t.f[i] > t.f[big]) big = i;
    }
    t.f[big] = (uint32_t)((int64_t)t.f[big] + (int64_t)PM - sum);
    t.c[0] = 0;
    for (int i = 0; i < n; ++i) t.c[i + 1] = t.c[i] + t.f[i];
    t.lut.resize(PM);
    for (int i = 0; i < n; ++i)
        for (uint32_t k = t.c[i]; k < t.c[i + 1]; ++k) t.lut[k] = (uint8_t)i;
    return t;
}

struct Sym { const Tab* t; uint16_t s; };

static size_t encode(const std::vector<Sym>& v, std::vector<uint8_t>& out) {
    out.resize(v.size() * 2 + 64);
    uint8_t* end = out.data() + out.size();
    uint8_t* p = end;
    uint32_t x = RL;
    for (size_t i = v.size(); i-- > 0;) {
        const Tab& t = *v[i].t;
        const uint32_t f = t.f[v[i].s], c = t.c[v[i].s];
        const uint32_t xmax = ((RL >> PB) << 8) * f;
        while (x >= xmax) { *--p = (uint8_t)x; x >>= 8; }
        x = ((x / f) << PB) + (x % f) + c;
    }
    p -= 4;
    std::memcpy(p, &x, 4);
    const size_t n = (size_t)(end - p);
    std::memmove(out.data(), p, n);
    out.resize(n);
    return n;
}

struct Dec {
    const uint8_t* p;
    uint32_t x;
    explicit Dec(const uint8_t* q) : p(q + 4) { std::memcpy(&x, q, 4); }
    int get(const Tab& t) {
        const uint32_t slot = x & (PM - 1);
        const int s = t.lut[slot];
        x = t.f[s] * (x >> PB) + slot - t.c[s];
        while (x < RL) x = (x << 8) | *p++;
        return s;
    }
};

static inline int nib(const uint8_t* w, int C, int r, int c) {
    const uint8_t b = w[(size_t)r * (C / 2) + c / 2];
    return (c & 1) ? (b >> 4) : (b & 15);
}

struct Model { Tab base[2], delta[2], val[2][3], zsign; };
struct Counts { double base[2][256] = {}, delta[2][256] = {}, val[2][3][16] = {}; };

static void count(const uint8_t* m, int R, int C, int k, bool exact, Counts& a) {
    const uint8_t* s = m + (size_t)R * C / 2;
    const int nb = C / 32;
    for (int r = 0; r < R; ++r) {
        int mn = 255;
        for (int b = 0; b < nb; ++b) mn = std::min(mn, (int)s[(size_t)r * nb + b]);
        a.base[k][mn] += 1;
        for (int b = 0; b < nb; ++b) {
            const int d = s[(size_t)r * nb + b] - mn;
            a.delta[k][d] += 1;
            for (int q = 0; q < 32; ++q) {
                int v = nib(m, C, r, b * 32 + q);
                v = v == 8 ? 0 : (v > 8 ? v - 1 : v);
                a.val[k][std::min(d, 2)][v] += 1;
            }
        }
    }
    (void)exact;
}

static void symbols(const uint8_t* m, int R, int C, int r0, int nr, int k, bool exact, const Model& md, std::vector<Sym>& v) {
    const uint8_t* s = m + (size_t)R * C / 2;
    const int nb = C / 32;
    for (int r = r0; r < r0 + nr; ++r) {
        int mn = 255;
        for (int b = 0; b < nb; ++b) mn = std::min(mn, (int)s[(size_t)r * nb + b]);
        v.push_back({&md.base[k], (uint16_t)mn});
        for (int b = 0; b < nb; ++b) {
            const int d = s[(size_t)r * nb + b] - mn;
            v.push_back({&md.delta[k], (uint16_t)d});
            const Tab* tv = &md.val[k][std::min(d, 2)];
            for (int q = 0; q < 32; ++q) {
                const int raw = nib(m, C, r, b * 32 + q);
                const int sym = raw == 8 ? 0 : (raw > 8 ? raw - 1 : raw);
                v.push_back({tv, (uint16_t)sym});
                if (exact && sym == 0) v.push_back({&md.zsign, (uint16_t)(raw == 8)});
            }
        }
    }
}

static bool decode_check(const uint8_t* stream, const uint8_t* m, int R, int C, int r0, int nr, int k, bool exact, const Model& md) {
    const uint8_t* s = m + (size_t)R * C / 2;
    const int nb = C / 32;
    Dec d(stream);
    for (int r = r0; r < r0 + nr; ++r) {
        const int mn = d.get(md.base[k]);
        for (int b = 0; b < nb; ++b) {
            const int dl = d.get(md.delta[k]);
            if (mn + dl != s[(size_t)r * nb + b]) return false;
            const Tab& tv = md.val[k][std::min(dl, 2)];
            for (int q = 0; q < 32; ++q) {
                int v = d.get(tv);
                if (v >= 8) v += 1;
                else if (exact && v == 0 && d.get(md.zsign)) v = 8;
                int raw = nib(m, C, r, b * 32 + q);
                if (!exact && raw == 8) raw = 0;
                if (v != raw) return false;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 3 || !p.open(argv[1], err)) return 1;
    const bool exact = std::atoi(argv[2]) != 0;
    std::vector<int> mx;
    uint64_t other = 0, total = 0;
    for (size_t i = 0; i < p.experts.size(); ++i) {
        total += p.experts[i].bytes;
        if (p.experts[i].c1 == ncx::C_MXFP4 || p.experts[i].c2 == ncx::C_MXFP4) mx.push_back((int)i);
    }
    Counts cnt;
    std::mutex mu;
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&]() {
                Counts a;
                std::vector<uint8_t> buf(4u << 20);
                for (size_t j; (j = next.fetch_add(1)) < mx.size();) {
                    const ncx::Expert& x = p.experts[(size_t)mx[j]];
                    if ((j % 4) || !p.pread_expert(x, buf.data())) continue;
                    if (x.c1 == ncx::C_MXFP4) count(buf.data(), 4096, 768, 0, exact, a);
                    if (x.c2 == ncx::C_MXFP4) count(buf.data() + x.w2off, 768, 4096, 1, exact, a);
                }
                std::lock_guard<std::mutex> g(mu);
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 256; ++i) { cnt.base[k][i] += a.base[k][i]; cnt.delta[k][i] += a.delta[k][i]; }
                    for (int c = 0; c < 3; ++c) for (int i = 0; i < 16; ++i) cnt.val[k][c][i] += a.val[k][c][i];
                }
            });
        for (auto& t : th) t.join();
    }
    Model md;
    for (int k = 0; k < 2; ++k) {
        md.base[k] = make_tab(cnt.base[k], 256);
        md.delta[k] = make_tab(cnt.delta[k], 256);
        for (int c = 0; c < 3; ++c) md.val[k][c] = make_tab(cnt.val[k][c], 15);
    }
    const double half[2] = {1, 1};
    md.zsign = make_tab(half, 2);

    std::atomic<size_t> next{0};
    std::atomic<uint64_t> raw_b{0}, comp_b{0}, bad{0}, nmat{0};
    std::atomic<uint64_t> dec_ns{0}, dec_w{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> buf(4u << 20), out;
            std::vector<Sym> v;
            for (size_t j; (j = next.fetch_add(1)) < mx.size();) {
                const ncx::Expert& x = p.experts[(size_t)mx[j]];
                if (!p.pread_expert(x, buf.data())) { ++bad; continue; }
                uint64_t comp = 0;
                for (int k = 0; k < 2; ++k) {
                    const int code = k ? x.c2 : x.c1;
                    const uint32_t mbytes = k ? x.bytes - x.w2off : x.w2off;
                    if (code != ncx::C_MXFP4) { comp += mbytes; continue; }
                    ++nmat;
                    const int R = k ? 768 : 4096, C = k ? 4096 : 768, G = k ? 16 : 64;
                    const uint8_t* m = buf.data() + (k ? x.w2off : 0);
                    for (int r0 = 0; r0 < R; r0 += G) {
                        v.clear();
                        symbols(m, R, C, r0, G, k, exact, md, v);
                        comp += encode(v, out) + 4;
                        const auto t0 = std::chrono::steady_clock::now();
                        const bool ok = decode_check(out.data(), m, R, C, r0, G, k, exact, md);
                        dec_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                        dec_w += (uint64_t)G * C;
                        if (!ok) ++bad;
                    }
                }
                raw_b += x.bytes;
                comp_b += comp;
            }
        });
    for (auto& t : th) t.join();
    const double MB = 1e6;
    std::printf("mode: %s\n", exact ? "bit-exact (sign of zero kept)" : "value-exact (+0 == -0)");
    std::printf("MXFP4 matrices coded: %llu, decode-check failures: %llu\n", (unsigned long long)nmat.load(), (unsigned long long)bad.load());
    std::printf("experts with MXFP4: %.0f MB -> %.0f MB (%.2f%%)\n", raw_b / MB, comp_b / MB, 100.0 * ((double)comp_b / raw_b - 1));
    std::printf("all experts: %.0f MB -> %.0f MB (%.2f%%); other-codec experts untouched: %.0f MB\n", total / MB, (total - raw_b + comp_b) / MB,
                100.0 * (((double)total - raw_b + comp_b) / total - 1), (double)(total - raw_b) / MB);
    std::printf("decode speed (with checks, 1 thread): %.0f M weights/s\n", dec_w / (dec_ns / 1e3));
    return bad ? 2 : 0;
}
