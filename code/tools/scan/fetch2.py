import json, os, re, sys, time, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
m, pat = sys.argv[1], re.compile(sys.argv[2])
nt = int(os.environ.get("NT", "16"))
base = f"https://huggingface.co/{m}/resolve/main/"
d = m.replace("/", "_"); os.makedirs(d, exist_ok=True)
h = json.load(open(d + ".hdr.json"))
class NoRedir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
op = urllib.request.build_opener(NoRedir)
cdn, lock = {}, threading.Lock()
def resolve(sh, force=False):
    with lock:
        if force or sh not in cdn or time.time() - cdn[sh][1] > 1800:
            for t in range(10):
                try:
                    op.open(urllib.request.Request(base + sh, method="HEAD"), timeout=60)
                except urllib.error.HTTPError as e:
                    if e.code in (301, 302, 307, 308): cdn[sh] = (e.headers["Location"], time.time()); break
                    time.sleep(15 * (t + 1))
        return cdn[sh][0]
todo = [k for k in h if pat.search(k)]
if os.environ.get("PART"):
    pi, pn = map(int, os.environ["PART"].split("/")); todo = todo[pi::pn]
def one(k):
    v = h[k]; fn = os.path.join(d, k)
    n = v["data_offsets"][1] - v["data_offsets"][0]
    if os.path.exists(fn) and os.path.getsize(fn) == n: return n
    a = v["base"] + v["data_offsets"][0]
    for t in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(resolve(v["shard"], t > 0), headers={"Range": f"bytes={a}-{a+n-1}"}), timeout=300).read()
            if len(b) == n:
                open(fn, "wb").write(b); return n
        except Exception as e:
            err = e; time.sleep(5 * (t + 1))
    raise RuntimeError(f"{k}: {err}")
t0 = time.time()
with ThreadPoolExecutor(nt) as ex: tot = sum(ex.map(one, todo))
print(m, len(todo), "tensors", "%.2f GB" % (tot / 1e9), "%.0f s" % (time.time() - t0))
