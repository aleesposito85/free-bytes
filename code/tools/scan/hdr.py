import json, struct, sys, urllib.request, collections
m = sys.argv[1]
base = f"https://huggingface.co/{m}/resolve/main/"
def get(url, rng=None):
    r = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    return urllib.request.urlopen(r, timeout=60).read()
idx = json.loads(get(base + (sys.argv[2] if len(sys.argv) > 2 else "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
out = {}
for sh in shards:
    n = struct.unpack("<Q", get(base + sh, (0, 7)))[0]
    h = json.loads(get(base + sh, (8, 8 + n - 1)))
    h.pop("__metadata__", None)
    for k, v in h.items():
        v["shard"] = sh; v["base"] = 8 + n
        out[k] = v
json.dump(out, open(m.replace("/", "_") + ".hdr.json", "w"))
c = collections.Counter(); b = collections.Counter()
for k, v in out.items():
    s = v["data_offsets"][1] - v["data_offsets"][0]
    key = (v["dtype"], ".".join(p if not p.isdigit() else "N" for p in k.split(".")))
    c[key] += 1; b[key] += s
tot = sum(b.values())
print(m, "shards", len(shards), "tensors", len(out), "GB %.1f" % (tot / 1e9))
for key, s in b.most_common(25):
    print("%8.2f GB %5d  %s %s  e.g. shape %s" % (s / 1e9, c[key], key[0], key[1], next(v["shape"] for k, v in out.items() if (v["dtype"], ".".join(p if not p.isdigit() else "N" for p in k.split("."))) == key)))
