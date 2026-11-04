# 11-04 밤샘: rc2 wm_3000 vs rc3s (RC 시뮬 2 + 실제 기록 전부로 이어 학습) — 학습에 안 쓴 실제 주행 8개에서, 차와 같은 기준(7%·두 칸 연속)
#  · 다가온 순간(앞 0.4m 안) 0.5초↑ 미리 경고: 움직이는 사람 / 멈춘 것  · 빈 곳(앞 1.5m↑) 괜히 위험 비율
import sys, glob, numpy as np
from pathlib import Path
sys.path[:0] = ["/w/src", "/w/rc"]
import wm_bev, car
car.AGV_FRONT = 0.15
RUNS = [178, 189, 191, 192, 194, 198, 199, 200]
cks = [("rc2-3000", "/w/results/rc/rc2/wm_3000.pt")] + [(f"rc3s-{s}", f"/w/results/rc/rc3s/wm_{s}.pt") for s in sys.argv[1:]]
data = {}
for n in RUNS:
    z = np.load(glob.glob(f"/w/data/rc_real/run_{n}_*.npz")[0])
    t = z["t"] - z["t"][0]
    trk = car.Tracker(); mv = []
    for k in range(len(t)):
        tr = trk.update(z["bev"][k], tuple(z["pose"][k]), t[k], z["rate"][k])
        mv.append(any(np.hypot(*x["v"]) > 0.3 and x["n"] >= 3 and np.hypot(*x["pts"].mean(0)) < 2.5 for x in tr))
    data[n] = (t, z["bev"], z["cmd"], z["fmin"], z["mode"], mv)
for name, ck in cks:
    if not Path(ck).exists():
        continue
    la = wm_bev.Lookahead(Path(ck), samples=4)
    for tau in (0.07, 0.10):
        out = {"움직이는 사람": [], "멈춘 것": []}; opens = []
        for n, (t, bev, cmd, fmin, mode, mv) in data.items():
            la.reset(); prev = (0.0, 0.0); risk = []
            for k in range(len(t)):
                la.observe(bev[k], prev); risk.append(la.risks([(0.2, 0.0)])[0][0]); prev = tuple(cmd[k])
            risk = np.array(risk); hot = (risk >= tau) & (np.r_[False, risk[:-1] >= tau] | (risk >= 0.15))
            moving = np.isin(mode, ["go", "slow", "creep", "wait"])
            opens += list(hot[moving & (fmin > 1.5)])
            k = 1
            while k < len(t):
                if fmin[k] < 0.4 <= fmin[k - 1] and mode[k - 1] in ("go", "slow", "creep"):
                    pre = [j for j in range(max(0, k - 20), k + 1) if hot[j]]
                    out["움직이는 사람" if any(mv[max(0, k - 15):k + 1]) else "멈춘 것"].append(t[k] - t[pre[0]] if pre else 0.0)
                    k += 15
                k += 1
        print(f"{name} 기준 {tau*100:.0f}%: " + " · ".join(f"{kk} {len(v)}번 0.5초↑ 미리 {np.mean(np.array(v) >= 0.5):.0%}" for kk, v in out.items())
              + f" · 빈 곳 괜히 {np.mean(opens):.1%}", flush=True)
