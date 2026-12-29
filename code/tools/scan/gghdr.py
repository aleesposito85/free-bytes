import struct, sys, json, urllib.request, collections
url = sys.argv[1]
def get(a, b):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=120).read()
buf = get(0, 32 << 20); p = 0
def rd(fmt):
    global p; v = struct.unpack_from("<" + fmt, buf, p); p += struct.calcsize(fmt); return v[0] if len(v) == 1 else v
def rstr():
    global p; n = rd("Q"); s = buf[p:p + n].decode("utf8", "replace"); p += n; return s
SZ = {0: "I", 1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "?", 8: None, 9: None, 10: "Q", 11: "q", 12: "d"}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        at = rd("I"); n = rd("Q"); return [rval(at) for _ in range(n)]
    return rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
magic, ver, nt, nkv = rd("I"), rd("I"), rd("Q"), rd("Q")
kv = {}
for _ in range(nkv):
    k = rstr(); t = rd("I"); v = rval(t)
    kv[k] = v if not isinstance(v, list) or len(v) < 20 else f"[{len(v)}]"
align = kv.get("general.alignment", 32)
ti = []
for _ in range(nt):
    name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; typ = rd("I"); off = rd("Q")
    ti.append([name, dims, typ, off])
data0 = (p + align - 1) // align * align
for t in ti: t[3] += data0
ti.sort(key=lambda t: t[3])
for i, t in enumerate(ti): t.append((ti[i + 1][3] if i + 1 < len(ti) else None))
json.dump({"kv": {k: str(v) for k, v in kv.items()}, "t": ti}, open("muse_ud.hdr.json", "w"))
TN = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16", 10: "Q2_K", 11: "Q3_K"}
c = collections.Counter(); b = collections.Counter()
for name, dims, typ, off, nxt in ti:
    if nxt: b[TN.get(typ, typ)] += nxt - off
    c[TN.get(typ, typ)] += 1
print({k: v for k, v in kv.items() if "block_count" in k or "architecture" in k or "expert" in k})
for k in b: print(k, c[k], "tensors", "%.2f GB" % (b[k] / 1e9))
