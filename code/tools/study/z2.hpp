#pragma once
#include "ncx_mxsq.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

namespace z2 {

constexpr int G = 64;

struct Layout {
    uint32_t S, ng, streams, total;
};

inline uint32_t row_bytes(int C, int pairs) { return (uint32_t)((C - pairs + 1) / 2); }

inline int nib(const uint8_t* w, int C, int r, int c) {
    const uint8_t b = w[(size_t)r * (C / 2) + c / 2];
    return (c & 1) ? (b >> 4) : (b & 15);
}

inline Layout encode(const uint8_t* raw, int R, int C, std::vector<uint8_t>& out) {
    const uint8_t* s = raw + (size_t)R * C / 2;
    Layout L;
    L.S = ncx::mxsq_scale_bytes((uint32_t)R, (uint32_t)C, ncx::mxsq_count_wide(s, R, C));
    L.ng = (uint32_t)((R + G - 1) / G);
    L.streams = (L.S + 4 * L.ng + (uint32_t)R + 15u) & ~15u;
    std::vector<uint8_t> pairs((size_t)R), codes;
    std::vector<uint32_t> base(L.ng);
    std::vector<uint8_t> st;
    st.reserve((size_t)R * C / 2);
    for (int r = 0; r < R; ++r) {
        if (r % G == 0) base[(size_t)(r / G)] = (uint32_t)st.size();
        codes.clear();
        int np = 0;
        for (int c = 0; c < C;) {
            const int v = nib(raw, C, r, c) == 8 ? 0 : nib(raw, C, r, c);
            if (v == 0 && c + 1 < C && (nib(raw, C, r, c + 1) & 7) == 0 && np < 255) {
                codes.push_back(8);
                ++np;
                c += 2;
            } else {
                codes.push_back((uint8_t)v);
                ++c;
            }
        }
        pairs[(size_t)r] = (uint8_t)np;
        for (size_t i = 0; i < codes.size(); i += 2) st.push_back((uint8_t)(codes[i] | ((i + 1 < codes.size() ? codes[i + 1] : 0) << 4)));
    }
    L.total = (L.streams + (uint32_t)st.size() + 63u) & ~63u;
    out.assign(L.total, 0);
    ncx::mxsq_pack(s, R, C, out.data());
    std::memcpy(out.data() + L.S, base.data(), 4 * (size_t)L.ng);
    std::memcpy(out.data() + L.S + 4 * L.ng, pairs.data(), (size_t)R);
    std::memcpy(out.data() + L.streams, st.data(), st.size());
    return L;
}

inline uint32_t row_start(const uint8_t* m, const Layout& L, int C, int r) {
    uint32_t b;
    std::memcpy(&b, m + L.S + 4 * (size_t)(r / G), 4);
    const uint8_t* p = m + L.S + 4 * L.ng;
    for (int i = r - r % G; i < r; ++i) b += row_bytes(C, p[i]);
    return L.streams + b;
}

inline bool check(const uint8_t* raw, const uint8_t* m, const Layout& L, int R, int C) {
    const uint8_t* p = m + L.S + 4 * L.ng;
    std::vector<uint8_t> e((size_t)C / 32);
    for (int r = 0; r < R; ++r) {
        const uint8_t* rs = m + row_start(m, L, C, r);
        const int n = C - p[r];
        int c = 0;
        for (int i = 0; i < n; ++i) {
            const int code = (rs[i >> 1] >> (4 * (i & 1))) & 15;
            const int cnt = code == 8 ? 2 : 1;
            for (int k = 0; k < cnt; ++k, ++c) {
                const int want = nib(raw, C, r, c) == 8 ? 0 : nib(raw, C, r, c);
                if (c >= C || (code == 8 ? 0 : code) != want) return false;
            }
        }
        if (c != C) return false;
        ncx::mxsq_expand_rows(m, R, C, r, 1, e.data());
        if (std::memcmp(e.data(), raw + (size_t)R * C / 2 + (size_t)r * (C / 32), (size_t)C / 32) != 0) return false;
    }
    return true;
}

}  // namespace z2
