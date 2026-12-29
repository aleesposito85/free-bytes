#!/bin/sh
# usage: mkpf.sh <src-root> <out> [extra nvcc flags]
cd /opt/strata-v100-work/tests/mxsq
SRC=$1; O=$2; shift 2
B=${B:-/opt/strata-v100-work/build-pf}
I="-I$SRC/engine/src/nemochonk/ncx -I$SRC/engine/third_party/stb -I$SRC/engine/src/nemochonk -I$SRC/engine/include -I$SRC/engine -I$SRC/engine/third_party/zstd-dec -I$SRC/engine/third_party/zstd-dec/common -I$SRC/engine/third_party/zstd-dec/decompress"
nice -n 5 /usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70 -DNCX_VERSION=\"0.1.94\" $I "$@" -o $O pfbench_dc.cu $SRC/engine/src/nemochonk/ncx/ncx_pack.cpp $B/libnemochonk_core.a $B/libncx_zstd.a -lcublas -lcublasLt -ldl -lpthread 2>&1 | grep -E "error|undefined" | head -20
echo MK-DONE
