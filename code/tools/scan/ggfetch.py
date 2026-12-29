import json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
url = sys.argv[1]; pat = re.compile(sys.argv[2]); h = json.load(open("muse_ud.hdr.json"))
os.makedirs("muse_ud", exist_ok=True)
todo = [t for t in h["t"] if pat.search(t[0]) and t[2] == 12]
def one(t):
    name, dims, typ, off, nxt = t
    n = (dims[0] // 256) * 144 * (1 if len(dims) == 1 else eval("*".join(map(str, dims[1:]))))
    fn = "muse_ud/" + name
    if os.path.exists(fn) and os.path.getsize(fn) == n: return n
    b = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={off}-{off+n-1}"}), timeout=600).read()
    assert len(b) == n; open(fn, "wb").write(b); return n
with ThreadPoolExecutor(4) as ex: tot = sum(ex.map(one, todo))
for t in todo: print(t[0], t[1])
print("%.2f GB" % (tot / 1e9))
