#include "ncx_pack.hpp"
#include <cstdio>
int main(int, char** argv) {
    ncx::Pack p;
    std::string err;
    if (!p.open(argv[1], err)) return 1;
    unsigned long long b0 = 0, b1 = 0;
    for (auto& x : p.experts) b0 += x.bytes;
    if (!p.squeeze_mx(8, err)) return 1;
    for (auto& x : p.experts) b1 += x.bytes;
    std::printf("file %llu\nexperts_before %llu\nexperts_after %llu\nsec4 %llu\n", (unsigned long long)p.size, b0, b1, (unsigned long long)p.sec_len[4]);
}
