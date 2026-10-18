"""v7 (10-17): 체크포인트를 '학습 창고 주행 성공'으로 고르면 시험 창고에서도 좋은 것이 골라지나 — 모델별 학습 창고(s003·s005·s008, 162장면) vs 시험 창고(270장면) 충돌 없이 도착."""
import glob
import json
import os

H = os.path.expanduser("~/agv")
M = {"v5c 22k": ("wm_wm_bev_v5c", "wm_v5c"), "v5c 30k": ("wm_v5c_30k",) * 2, "v5c 38k": ("wm_v5c_38k",) * 2,
     "v6a_ctrl 22k": ("wm_v6actrl_22k",) * 2, "v6a_ctrl 38k": ("wm_v6a_ctrl",) * 2, "v6b 22k": ("wm_v6b_motion",) * 2}
ok = lambda r: bool(r.get("arrived")) and not r.get("contact")


def score(envs, name):
    n = s = 0
    for d in envs:
        for f in glob.glob(f"{H}/{d}/eval5_v2_{name}_r0_*/results.json"):
            for sc in json.load(open(f)):
                r = next(v for v in sc.values() if isinstance(v, dict) and "arrived" in v)
                n += 1; s += ok(r)
    return s, n


rows = []
for m, (tr, te) in M.items():
    a, na = score(["wh/s003", "wh/s005", "wh/s008"], tr)
    b, nb = score(["fc", "wh/s101", "wh/s102", "wh/s103", "wh/s104"], te)
    rows.append((m, a, na, b, nb))
    print(f"{m:13s} 학습 창고 {a}/{na} · 시험 창고 {b}/{nb}")
r = [x for x in rows if x[2] == 162 and x[4] == 270]
if len(r) >= 3:
    rank = lambda v: [sorted(v).index(x) for x in v]
    ra, rb = rank([x[1] for x in r]), rank([x[3] for x in r])
    n = len(r); rho = 1 - 6 * sum((p - q) ** 2 for p, q in zip(ra, rb)) / (n * (n * n - 1))
    best = max(r, key=lambda x: x[1])
    print(f"순위 상관(스피어만) {rho:.2f} · 학습 창고 1등 = {best[0]} → 시험 창고 {best[3]}/270 (시험 1등 {max(x[3] for x in r)})")
