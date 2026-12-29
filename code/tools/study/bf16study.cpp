#include "ncx_pack.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

int main(int argc, char** argv) {
    ncx::Pack p;
    std::string err;
    if (argc < 2 || !p.open(argv[1], err)) return 1;
    double tot = 0, fit16 = 0, fit8 = 0, hsum = 0, nall = 0;
    std::map<std::string, double> by;
    std::vector<uint8_t> buf;
    for (auto& t : p.tensors) {
        if (t.fmt != "BF16") continue;
        buf.resize(t.bytes);
        p.pread_all(buf.data(), t.off, t.bytes);
        const uint16_t* v = reinterpret_cast<const uint16_t*>(buf.data());
        const size_t n = t.bytes / 2;
        double hist[256] = {};
        for (size_t i = 0; i < n; ++i) hist[(v[i] >> 7) & 255] += 1;
        int best16 = 0, best8 = 0;
        double c16 = 0, c8 = 0;
        for (int lo = 0; lo < 256; ++lo) {
            double a = hist[0], b = hist[0];
            for (int e = lo; e < lo + 16 && e < 256; ++e) if (e) a += hist[e];
            for (int e = lo; e < lo + 8 && e < 256; ++e) if (e) b += hist[e];
            if (a > c16) { c16 = a; best16 = lo; }
            if (b > c8) { c8 = b; best8 = lo; }
        }
        double h = 0;
        for (int e = 0; e < 256; ++e) if (hist[e]) h -= hist[e] / n * std::log2(hist[e] / n);
        tot += t.bytes; fit16 += c16; fit8 += c8; hsum += h * n; nall += n;
        std::string key = t.name.substr(t.name.find('.') == std::string::npos ? 0 : t.name.rfind('.', t.name.size() - 8) + 1);
        by[t.name.substr(t.name.find_last_of('.', t.name.size() - 8) + 1)] += t.bytes;
    }
    std::printf("BF16 trunk: %.1f MB, %.0f M values\n", tot / 1e6, nall / 1e6);
    std::printf("exponent entropy %.2f bits (stored 8); values inside the best 16-exponent window per tensor: %.3f%%, 8-exponent window: %.3f%%\n", hsum / nall,
                100 * fit16 / nall, 100 * fit8 / nall);
    std::vector<std::pair<double, std::string>> v;
    for (auto& kv : by) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (int i = 0; i < 6 && i < (int)v.size(); ++i) std::printf("  %-28s %.1f MB\n", v[i].second.c_str(), v[i].first / 1e6);
    return 0;
}
