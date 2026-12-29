import json, os, sys
m = sys.argv[1]; d = m.replace("/", "_"); h = json.load(open(d + ".hdr.json"))
for k, v in h.items():
    if not (k.endswith("_scales") or k.endswith(".scale") or k.endswith("weight_scale")): continue
    fn = os.path.join(d, k)
    if not os.path.exists(fn): continue
    s = v["shape"]; E, R, nb = (s[0], s[1], s[2]) if len(s) == 3 else (1, s[0], s[1])
    p = k.split(".")
    w = [x for x in p if x in ("w1", "w2", "w3")] or [p[-1].replace("_scales", "")]
    print(fn, E, R, nb, ("mtp_" if k.startswith("mtp") else "") + w[0])
