import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FONT = "Helvetica, Arial, sans-serif"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.e = w, h, []

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, sw=1):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.e.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 0):.2f}" height="{max(h, 0):.2f}" rx="{rx}" fill="{fill}"{s}/>')

    def line(self, x1, y1, x2, y2, c=GRID, w=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.e.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}"{d}/>')

    def text(self, x, y, t, size=11, c=INK, anchor="start", weight="normal", rot=None, mono=False):
        f = "Menlo, Consolas, monospace" if mono else FONT
        r = f' transform="rotate({rot} {x:.2f} {y:.2f})"' if rot is not None else ""
        t = str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.e.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{f}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}"{r}>{t}</text>')

    def save(self, name):
        body = "\n".join(self.e)
        open(os.path.join(HERE, name), "w").write(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'<rect width="100%" height="100%" fill="#ffffff"/>\n{body}\n</svg>\n')


def fig_scale_map():
    b = open(os.path.join(DATA, "flash_l5_e0_w1_scale.bin"), "rb").read()
    NB, R = 48, 96
    rows = [list(b[r * NB:(r + 1) * NB]) for r in range(R)]
    lo, hi = min(min(r) for r in rows), max(max(r) for r in rows)
    cw, ch = 7, 3.2
    s = Svg(820, 430)
    s.text(20, 22, "One expert's block exponents (NemoChonk-Flash-422B, layer 5, expert 0, w1; first 96 of 7,168 rows)", 13, weight="bold")
    x0, y0 = 60, 58
    s.text(x0, y0 - 12, f"Raw UE8M0 exponent (8 bits each; values {lo}–{hi} here)", 11, INK2)
    for r, row in enumerate(rows):
        for k, v in enumerate(row):
            i = round((v - lo) / max(1, hi - lo) * (len(SEQ) - 1))
            s.rect(x0 + k * cw, y0 + r * ch, cw, ch, SEQ[i])
    s.text(x0 - 8, y0 + 4, "row 0", 9, INK2, "end")
    s.text(x0 - 8, y0 + R * ch, f"row {R - 1}", 9, INK2, "end")
    s.text(x0 + NB * cw / 2, y0 + R * ch + 16, "block (32 weights each) →", 10, INK2, "middle")
    x1 = x0 + NB * cw + 90
    cols = ["#f3f3f3", "#84b9f3", "#1757ac"]
    s.text(x1, y0 - 12, "Exponent − row minimum (what v2/v3 store)", 11, INK2)
    for r, row in enumerate(rows):
        m = min(row)
        for k, v in enumerate(row):
            s.rect(x1 + k * cw, y0 + r * ch, cw, ch, cols[min(2, v - m)])
    s.text(x1 + NB * cw / 2, y0 + R * ch + 16, "block →", 10, INK2, "middle")
    ly = y0 + R * ch + 40
    for i, (c, t) in enumerate(zip(cols, ["0", "+1", "+2"])):
        s.rect(x1 + i * 70, ly, 12, 12, c, stroke="#bdbdbd" if i == 0 else None)
        s.text(x1 + i * 70 + 18, ly + 10, t, 10, INK)
    allr = [list(b[r * NB:(r + 1) * NB]) for r in range(len(b) // NB)]
    sp = [max(r) - min(r) for r in allr]
    s.text(x0, ly + 10, f"Whole matrix: {100 * sp.count(0) / len(sp):.1f}% of rows constant, {100 * sp.count(1) / len(sp):.1f}% span 2 values, "
                        f"{100 * sp.count(2) / len(sp):.1f}% span 3 values, {100 * sum(x > 2 for x in sp) / len(sp):.1f}% more", 10, INK2)
    s.save("fig1_scale_map.svg")


def fig_worked_example():
    b = open(os.path.join(DATA, "flash_l5_e0_w1_scale.bin"), "rb").read()
    row = list(b[:48]); m = min(row)
    s = Svg(820, 300)
    s.text(20, 22, "Encoding one real row (48 blocks) losslessly", 13, weight="bold")
    y = 50
    s.text(20, y + 12, "raw: 48 B", 11, weight="bold")
    for k, v in enumerate(row):
        s.rect(120 + k * 14, y, 13, 18, "#f3f3f3", stroke="#cfcfcf", sw=0.5)
        s.text(120 + k * 14 + 6.5, y + 13, v, 7, INK, "middle", mono=True)
    y = 110
    s.text(20, y + 12, "v2: 14 B", 11, weight="bold")
    s.rect(120, y, 40, 18, SER[0]); s.text(140, y + 13, f"base {m}", 8, "#ffffff", "middle")
    s.text(120, y + 32, "u16 header", 9, INK2)
    s.text(166, y + 46, "", 9, INK2)
    for k, v in enumerate(row):
        s.rect(166 + k * 9, y, 8, 18, ["#f3f3f3", "#84b9f3", "#1757ac", "#0e3d7e"][v - m], stroke="#cfcfcf", sw=0.5)
    s.text(240, y + 32, "← 2-bit code per block (12 B)", 9, INK2)
    y = 170
    s.text(20, y + 12, "v3: 7 B", 11, weight="bold")
    s.rect(120, y, 30, 18, SER[1]); s.text(135, y + 13, "hdr", 8, "#ffffff", "middle")
    s.text(120, y + 32, "u8 header: mode 0 + base offset", 9, INK2)
    for k, v in enumerate(row):
        s.rect(156 + k * 5, y, 4.5, 18, ["#f3f3f3", "#1757ac"][v - m], stroke="#cfcfcf", sw=0.3)
    s.text(300, y + 32, "← 1 bit per block (6 B): this row spans only 2 values", 9, INK2)
    s.text(20, 250, f"Decoding is exact: exponent = base + code. Row minimum here is {m}; the row uses {len(set(row))} distinct values.", 10, INK2)
    s.text(20, 266, "Rows spanning 3–4 values use 2-bit codes; rarer rows are stored raw, so every matrix stays random-access.", 10, INK2)
    s.save("fig2_worked_example.svg")


def fig_layouts():
    s = Svg(820, 260)
    s.text(20, 22, "Scale-region layouts (per matrix; 4-bit nibbles unchanged, stored before the scales; not to scale)", 13, weight="bold")
    items = [
        ("raw MXFP4", [("UE8M0 scale per block (R × K/32 B)", 600, "#d9d9d9")]),
        ("v2 (SQ)", [("u16/row", 70, SER[0]), ("2-bit codes (R × K/128 B)", 300, "#84b9f3"), ("wide rows raw", 90, "#d9d9d9")]),
        ("v3 (SQ3)", [("u8/row", 40, SER[1]), ("slot: 1-bit codes or u16 index (R × K/256 B)", 220, "#f7b48f"), ("2-bit rows", 90, "#84b9f3"), ("raw", 30, "#d9d9d9")]),
        ("dead-drop", [("live bitmap + prefix (640 B)", 120, SER[2]), ("nibbles + scales of live rows only (v2 or v3)", 440, "#9fe3d3")]),
    ]
    for i, (name, parts) in enumerate(items):
        y = 50 + i * 50
        s.text(20, y + 15, name, 11, weight="bold")
        x = 120
        for t, w, c in parts:
            s.rect(x, y, w - 2, 22, c, rx=2)
            s.text(x + 6, y + 15, t, 9, INK)
            x += w
    s.save("fig3_layouts.svg")


def fig_savings():
    r = json.load(open(os.path.join(DATA, "results.json")))
    models = r["models"]
    s = Svg(820, 380)
    s.text(20, 22, "Lossless saving on expert bytes (full-model scale scans)", 13, weight="bold")
    s.text(20, 44, "(a) Scale layouts only", 11, INK2)
    x0, y0, H, xr = 60, 60, 220, 470
    vmax = 6.0
    for v in range(0, 7):
        y = y0 + H - v / vmax * H
        s.line(x0, y, xr, y)
        s.text(x0 - 6, y + 4, f"{v}%", 9, INK2, "end")
    gw = (xr - x0) / len(models)
    for i, mdl in enumerate(models):
        gx = x0 + i * gw + 12
        bw = (gw - 24) / 2
        for j, (k, c) in enumerate([("v2", SER[0]), ("v3", SER[1])]):
            v = mdl[k]; h = v / vmax * H
            s.rect(gx + j * bw + 1, y0 + H - h, bw - 2, h, c, rx=2)
            s.text(gx + j * bw + bw / 2, y0 + H - h + 13, f"{v:.2f}".rstrip("0").rstrip("."), 9, "#ffffff", "middle")
        if mdl.get("limit"):
            y = y0 + H - mdl["limit"] / vmax * H
            s.line(gx - 2, y, gx + 2 * bw + 2, y, INK, 1.5, "4 3")
        for li, part in enumerate(mdl["name"].split("\n")):
            s.text(gx + bw, y0 + H + 14 + 11 * li, part, 9, INK, "middle")
    ly = y0 + H + 44
    s.rect(x0, ly, 12, 12, SER[0], rx=2); s.text(x0 + 18, ly + 10, "v2", 10)
    s.rect(x0 + 50, ly, 12, 12, SER[1], rx=2); s.text(x0 + 68, ly + 10, "v3", 10)
    s.line(x0 + 110, ly + 6, x0 + 136, ly + 6, INK, 1.5, "4 3"); s.text(x0 + 142, ly + 10, "scale entropy limit", 10)
    s.text(500, 44, "(b) Adding dead-neuron removal", 11, INK2)
    x1, xr1 = 540, 800
    vmax = 22.0
    for v in range(0, 23, 4):
        y = y0 + H - v / vmax * H
        s.line(x1, y, xr1, y)
        s.text(x1 - 6, y + 4, f"{v}%", 9, INK2, "end")
    dm = r["dead_models"]
    gw = (xr1 - x1) / len(dm)
    for i, mdl in enumerate(dm):
        gx = x1 + i * gw + 10
        bw = (gw - 20) / 3
        for j, (v, c, outline) in enumerate([(mdl["scales"], SER[1], False), (mdl["dead"], SER[2], False), (mdl["both"], SER[2], True)]):
            h = v / vmax * H
            if outline: s.rect(gx + j * bw + 1.5, y0 + H - h, bw - 3, h, "#ffffff", rx=2, stroke=c, sw=1.5)
            else: s.rect(gx + j * bw + 1, y0 + H - h, bw - 2, h, c, rx=2)
            s.text(gx + j * bw + bw / 2, y0 + H - h - 4, f"{v:.2f}".rstrip("0").rstrip("."), 9, INK, "middle")
        for li, part in enumerate(mdl["name"].split("\n")):
            s.text(gx + 1.5 * bw, y0 + H + 14 + 11 * li, part, 9, INK, "middle")
    s.rect(x1 - 40, ly, 12, 12, SER[1], rx=2); s.text(x1 - 22, ly + 10, "scales", 10)
    s.rect(x1 + 30, ly, 12, 12, SER[2], rx=2); s.text(x1 + 48, ly + 10, "+ w1 dead rows", 10)
    s.rect(x1 + 140, ly, 12, 12, "#ffffff", rx=2, stroke=SER[2], sw=1.5); s.text(x1 + 158, ly + 10, "+ w2 dead columns", 10)
    s.text(x1 + 158, ly + 24, "(built: costs speed, see text)", 9, INK2)
    s.save("fig5_savings.svg")


def fig_spread():
    import re as _re
    sp = {}
    n = json.load(open(os.path.join(DATA, "nano_umax.json")))
    sp["NemoChonk-Nano w1"] = n["spread_w1"]; sp["NemoChonk-Nano w2"] = n["spread_w2"]
    cur, kind = None, None
    for l in open(os.path.join(DATA, "fullscan.txt")):
        if l.startswith("mtp_"): kind = "mtp"
        if l.startswith("=="): cur = "NemoChonk-Flash" if "NemoChonk" in l else "DeepSeek-V4-Flash"
        m = _re.match(r"(w[123])\s+mats", l)
        if m: kind = m.group(1)
        m2 = _re.match(r"\s+spread ([\d ]+)", l)
        if m2 and cur and not l.startswith("mtp"):
            if kind in ("w1", "w2", "w3") and f"{cur} {kind}" not in sp: sp[f"{cur} {kind}"] = [int(x) for x in m2.group(1).split()]
    rows = [k for k in ["NemoChonk-Nano w1", "NemoChonk-Nano w2", "NemoChonk-Flash w1", "NemoChonk-Flash w2", "DeepSeek-V4-Flash w1", "DeepSeek-V4-Flash w2", "DeepSeek-V4-Flash w3"] if k in sp]
    cols = ["#e8f1fc", "#9dc8f7", "#519ced", "#2370cd", "#0f4a96", INK]
    labels = ["0 (constant)", "1", "2", "3", "4", "5+"]
    s = Svg(820, 80 + 30 * len(rows) + 50)
    s.text(20, 22, "Spread of exponents within a row (max − min), share of rows", 13, weight="bold")
    x0, W = 190, 590
    for i, k in enumerate(rows):
        y = 44 + i * 30
        v = sp[k]; t = sum(v); x = x0
        s.text(x0 - 10, y + 14, k, 10, INK, "end")
        for j, c in enumerate(v):
            w = W * c / t
            if w > 0: s.rect(x, y, max(w - 1, 0.5), 20, cols[j])
            if w > 34: s.text(x + w / 2, y + 14, f"{100 * c / t:.0f}%", 9, "#ffffff" if j >= 2 else INK, "middle")
            x += w
    ly = 44 + 30 * len(rows) + 12
    for j, (c, t) in enumerate(zip(cols, labels)):
        s.rect(x0 + j * 95, ly, 12, 12, c, stroke="#bdbdbd" if j == 0 else None)
        s.text(x0 + j * 95 + 18, ly + 10, t, 10)
    s.text(x0, ly + 34, "v2 stores spreads 0–3 in 2 bits; v3 stores spreads 0–1 in 1 bit and 2–3 in 2 bits; 4+ rows are stored raw.", 10, INK2)
    s.save("fig4_spread.svg")


def fig_dead():
    import re as _re
    n = json.load(open(os.path.join(DATA, "nano_umax.json")))
    L, E = n["L"], n["E"]
    s = Svg(820, 470)
    s.text(20, 22, "Dead neurons (all-zero column of the expert's down projection)", 13, weight="bold")
    s.text(20, 46, f"(a) NemoChonk-Nano-95B, every expert ({L} MoE layers × {E} experts; native MXFP4 experts), share of 4,096 neurons dead", 11, INK2)
    x0, y0, cw, ch = 60, 58, 1.25, 5.2
    ramp = ["#f3f3f3", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    edges = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    for l in range(L):
        for e in range(E):
            v = n["dead"][l * E + e]
            if v < 0: continue
            f = v / 4096
            k = max(i for i, t in enumerate(edges) if f >= t) if f > 0 else 0
            s.rect(x0 + e * cw, y0 + l * ch, cw, ch, ramp[k])
        if l % 4 == 0: s.text(x0 - 6, y0 + l * ch + 5, f"L{l}", 8, INK2, "end")
    s.text(x0 + E * cw / 2, y0 + L * ch + 14, "expert →", 9, INK2, "middle")
    lx = x0 + E * cw + 20
    for i, (c, t) in enumerate(zip(ramp, ["0", ">0", "≥0.5%", "≥1%", "≥2%", "≥5%", "≥10%", "≥20%"])):
        s.rect(lx, y0 + i * 16, 12, 12, c, stroke="#bdbdbd" if i == 0 else None)
        s.text(lx + 18, y0 + i * 16 + 10, t, 9)
    tot = sum(v for v in n["dead"] if v >= 0) / (4096 * sum(1 for v in n["dead"] if v >= 0))
    s.text(lx, y0 + 8 * 16 + 14, "overall", 9, INK)
    s.text(lx, y0 + 8 * 16 + 26, f"{100 * tot:.2f}%", 9, INK)
    d = []
    for l in open(os.path.join(DATA, "ncf_dead_perlayer.txt")):
        m = _re.match(r"L(\d+) .*= ([\d.]+)%", l); d.append((int(m.group(1)), float(m.group(2))))
    y1 = 250
    s.text(20, y1 - 8, "(b) NemoChonk-Flash-422B, per MoE layer (16 experts sampled per layer), % of 7,168 neurons dead", 11, INK2)
    H, bx0 = 150, 60
    for v in range(0, 81, 20):
        y = y1 + H - v / 80 * H
        s.line(bx0, y, 800, y)
        s.text(bx0 - 6, y + 4, f"{v}%", 9, INK2, "end")
    bw = (800 - bx0) / len(d)
    for i, (layer, v) in enumerate(d):
        h = v / 80 * H
        s.rect(bx0 + i * bw + 1, y1 + H - h, bw - 2, max(h, 0.6), SER[0], rx=1)
        if i % 3 == 0: s.text(bx0 + i * bw + bw / 2, y1 + H + 12, str(layer), 8, INK2, "middle")
    s.text(bx0 + (800 - bx0) / 2, y1 + H + 26, "MoE layer index (Mistral numbering)", 9, INK2, "middle")
    s.text(bx0, y1 + H + 46, f"Mean over layers {sum(v for _, v in d) / len(d):.1f}%; the first 12 MoE layers average {sum(v for _, v in d[:12]) / 12:.0f}%, the last 24 average {sum(v for _, v in d[12:]) / 24:.1f}%.", 10, INK)
    s.save("fig6_dead.svg")


def fig_kernels():
    t = open(os.path.join(DATA, "t60_pfb.log")).read()
    res, mode = {}, None
    for l in t.splitlines():
        m = re.match(r"mode\s+(\d+):", l)
        if m: mode = int(m.group(1)); continue
        m = re.search(r"decode T=(\d+) .*\(w1\s+([\d.]+), w2\s+([\d.]+)\)", l)
        if m and mode: res[(mode, "w1", int(m.group(1)))] = float(m.group(2)); res[(mode, "w2", int(m.group(1)))] = float(m.group(3))
        m = re.search(r"prefill T=\s*(\d+) np=\s*\d+:\s+([\d.]+)", l)
        if m and mode: res[(mode, "pf", int(m.group(1)))] = float(m.group(2))
    groups = [("decode w1, T=1", "w1", 1), ("decode w1, T=8", "w1", 8), ("decode w2, T=1", "w2", 1), ("decode w2, T=8", "w2", 8), ("prefill, T=4096", "pf", 4096)]
    modes = [(10, "v2", SER[0]), (12, "v2 + dead-drop", SER[2]), (13, "v3", SER[1]), (14, "v3 + dead-drop", SER[6])]
    s = Svg(820, 370)
    s.text(20, 22, "Kernel time vs raw MXFP4 (V100, one real layer, 512 experts; outputs bit-identical)", 13, weight="bold")
    x0, y0, H = 70, 56, 220
    lo, hi = -10, 30
    zy = y0 + H * hi / (hi - lo)
    for v in range(lo, hi + 1, 5):
        y = y0 + H * (hi - v) / (hi - lo)
        s.line(x0, y, 800, y, INK if v == 0 else GRID, 1)
        s.text(x0 - 8, y + 4, f"{v:+d}%" if v else "0", 10, INK2, "end")
    gw = (800 - x0) / len(groups)
    for i, (name, k, T) in enumerate(groups):
        gx = x0 + i * gw + 14
        bw = (gw - 28) / len(modes)
        base = res[(9, k, T)]
        for j, (md, _, c) in enumerate(modes):
            v = 100 * (res[(md, k, T)] / base - 1)
            y = y0 + H * (hi - v) / (hi - lo)
            s.rect(gx + j * bw + 1, min(y, zy), bw - 2, abs(zy - y), c, rx=2)
            s.text(gx + j * bw + bw / 2, (y - 4) if v >= 0 else (y + 11), f"{v:+.0f}", 8, INK, "middle")
        s.text(gx + len(modes) * bw / 2, y0 + H + 16, name, 10, INK, "middle")
    ly = y0 + H + 40
    for j, (_, nm, c) in enumerate(modes):
        s.rect(x0 + j * 160, ly, 12, 12, c, rx=2)
        s.text(x0 + j * 160 + 18, ly + 10, nm, 10)
    s.text(x0, ly + 34, "Lower is faster. Decode w1 keeps a 9–27% kernel cost (about 1–2% of decode time); a branch-free prologue did not reduce it.", 10, INK2)
    s.save("fig7_kernels.svg")


if __name__ == "__main__":
    fig_scale_map(); fig_worked_example(); fig_layouts(); fig_spread(); fig_savings(); fig_dead(); fig_kernels()
    print("ok")
