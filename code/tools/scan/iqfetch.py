import json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
url, pat = sys.argv[1], re.compile(sys.argv[2]); h = json.load(open("muse_gsq.hdr.json"))
BS = {16: 66, 17: 74, 22: 82, 18: 98}
os.makedirs("muse_gsq", exist_ok=True)
todo = [t for t in h["t"] if pat.search(t[0]) and t[2] in BS]
def one(t):
    name, dims, typ, off, nxt = t
    n = 1
    for x in dims: n *= x
    n = n // 256 * BS[typ]; fn = "muse_gsq/" + name
    if not (os.path.exists(fn) and os.path.getsize(fn) == n):
        b = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={off}-{off+n-1}"}), timeout=600).read()
        assert len(b) == n; open(fn, "wb").write(b)
    return f"{fn} {typ} {dims[0]}"
with ThreadPoolExecutor(4) as ex: print("\n".join(ex.map(one, todo)))
