"""v7 설계용 (10-20): 어려운 장면 600개에서 등속 예측은 성공하고 Dreamer는 실패한 장면(그 반대도)의 실패 방식."""
import glob, json, math, os, re, collections
H = os.path.expanduser("~/agv")
ok = lambda r: bool(r.get("arrived")) and not r.get("contact")
def v_end(r, win=0.5):
    tr = r.get("traj") or []
    if len(tr) < 3: return 0.0
    F = round(r["time_s"] * 30); j = max(0, min(len(tr) - 2, (F - int(win * 30)) // 10))
    return math.dist(tr[j], tr[-1]) / max((F - 10 * j) / 30, 1e-3)
def mode(r):
    if ok(r): return "성공"
    if r.get("contact"):
        what = "랙" if r.get("hit") == "static" else (r.get("hit_obj") or "물체").split("·")[0]
        return f"충돌({what}, {'움직이다' if v_end(r) >= 0.1 else '멈춘 채'})"
    return "시간초과"
rows = collections.defaultdict(dict)
for d in ["fc", "wh/s101", "wh/s102", "wh/s103", "wh/s104"]:
    for f in glob.glob(f"{H}/{d}/eval5_h7_*_*_*/results.json"):
        m = re.match(r"eval5_h7_(rule|cv|v5c|v6b)_\d+_\d+$", f.split("/")[-2])
        if not m: continue
        for s in json.load(open(f)):
            r = next(v for v in s.values() if isinstance(v, dict) and "arrived" in v)
            rows[(d, s["ri"], s["seed"])][m.group(1)] = (r, s.get("danger"))
S = [v for v in rows.values() if all(c in v for c in ("rule", "cv", "v5c", "v6b"))]
for wm in ("v5c", "v6b"):
    for a, b in (("cv", wm), (wm, "cv")):
        L = [v for v in S if ok(v[a][0]) and not ok(v[b][0])]
        print(f"\n[{a}만 성공, {b} 실패] {len(L)}장면")
        print("  종류:", dict(collections.Counter(v[a][1] for v in L).most_common()))
        print(f"  {b}의 실패 방식:", dict(collections.Counter(mode(v[b][0]) for v in L).most_common()))
print("\n[전체 실패 방식] 방법별")
for c in ("rule", "cv", "v5c", "v6b"):
    print(f"  {c}:", dict(collections.Counter(mode(v[c][0]) for v in S if not ok(v[c][0])).most_common()))
print("\n[둘 다 실패(등속·v5c·v6b 모두)]", sum(1 for v in S if not any(ok(v[c][0]) for c in ("cv", "v5c", "v6b"))), "장면")
