"""평가 A 집계 (10-19): 어려운 위험 종류만(emerge·hesitate·forklift·stopgo) 새 장면 600개 — 규칙·등속·v5c·v6b, 같은 장면끼리 짝 비교."""
import glob, json, math, os, re, collections
H = os.path.expanduser("~/agv")
ok = lambda r: bool(r.get("arrived")) and not r.get("contact")
rows = collections.defaultdict(dict)
for d in ["fc", "wh/s101", "wh/s102", "wh/s103", "wh/s104"]:
    for f in glob.glob(f"{H}/{d}/eval5_h7_*_*_*/results.json"):
        m = re.match(r"eval5_h7_(rule|cv|v5c|v6b|cvwm)_\d+_\d+$", f.split("/")[-2])
        if not m:
            continue
        for s in json.load(open(f)):
            r = next(v for v in s.values() if isinstance(v, dict) and "arrived" in v)
            rows[(d, s["ri"], s["seed"])][m.group(1)] = (r, s.get("danger"))
C = ["rule", "cv", "v5c", "v6b", "cvwm"]
S = [v for v in rows.values() if all(c in v for c in C)]
print(f"장면 {len(rows)} · 네 방법 모두 끝난 장면 {len(S)}")
for c in C:
    hit = [v[c][0] for v in S if v[c][0].get("contact")]
    print(f"  {c}: 충돌 없이 도착 {sum(ok(v[c][0]) for v in S)}/{len(S)} · 충돌 {len(hit)} (랙 {sum(r.get('hit') == 'static' for r in hit)}) · 시간초과 {sum(not v[c][0].get('arrived') and not v[c][0].get('contact') for v in S)}")
def mc(x, y):
    b = sum(ok(v[x][0]) and not ok(v[y][0]) for v in S); c = sum(ok(v[y][0]) and not ok(v[x][0]) for v in S); n = b + c
    return b, c, (min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0)
for x, y in [("rule", "cv"), ("rule", "v5c"), ("rule", "v6b"), ("cv", "v5c"), ("cv", "v6b"), ("v5c", "v6b"), ("cv", "cvwm"), ("v5c", "cvwm"), ("rule", "cvwm")]:
    b, c, p = mc(x, y)
    print(f"  짝 비교 {x} vs {y}: {x}만 성공 {b} · {y}만 성공 {c} · p = {p:.2g}")
print("위험 종류별 충돌 없이 도착 (규칙 · 등속 · v5c · v6b)")
K = collections.defaultdict(lambda: collections.Counter())
for v in S:
    k = v["rule"][1]
    K[k]["n"] += 1
    for c in C:
        K[k][c] += ok(v[c][0])
for k, n in sorted(K.items(), key=lambda kv: -kv[1]["n"]):
    print(f"  {k}: {n['n']}장면 · " + " · ".join(str(n[c]) for c in C))
