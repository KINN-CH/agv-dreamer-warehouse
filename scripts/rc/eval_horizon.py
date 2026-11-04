# 11-03: 상상 길이(H)만 바꿔 보기 — 같은 rc2 가중치. 0.2m/s에서 2초 = 0.4m라 옆에서 0.8~1m 앞을 가로지르는 사람은 '2초 안 충돌 아님'
#  · 다가온 순간(앞 0.4m 안) 0.5초↑ 미리 경고 (움직이는 사람/멈춘 것) · 빈 곳(앞 1.5m↑) 괜히 위험(두 칸 연속) — 기준은 H마다 빈 곳 비율로 따로 봄
import sys, glob, numpy as np
from pathlib import Path
sys.path[:0] = ["/w/src", "/w/rc"]
import wm_bev, car
car.AGV_FRONT = 0.15
runs = [int(x) for x in sys.argv[2:]]
la = wm_bev.Lookahead(Path("/w/results/rc/rc2/wm_3000.pt"), samples=4)
for H in [int(h) for h in sys.argv[1].split(",")]:
    wm_bev.H = H
    for tau in (0.07, 0.10, 0.15):
        out = {"움직이는 사람": [], "멈춘 것": []}; opens = []
        for n in runs:
            f = glob.glob(f"/w/data/rc_real/run_{n}_*.npz")
            if not f: continue
            z = np.load(f[0])
            t, bev, cmd, fmin, mode, pose, rate = z["t"] - z["t"][0], z["bev"], z["cmd"], z["fmin"], z["mode"], z["pose"], z["rate"]
            if not hasattr(la, "_cache"): la._cache = {}
            key = (n, H)
            if key not in la._cache:
                la.reset(); prev = (0.0, 0.0); risk = []; trk = car.Tracker(); mv = []
                for k in range(len(t)):
                    la.observe(bev[k], prev); risk.append(la.risks([(0.2, 0.0)])[0][0]); prev = tuple(cmd[k])
                    tr = trk.update(bev[k], tuple(pose[k]), t[k], rate[k])
                    mv.append(any(np.hypot(*x["v"]) > 0.3 and x["n"] >= 3 and np.hypot(*x["pts"].mean(0)) < 2.5 for x in tr))
                la._cache[key] = (np.array(risk), mv)
            risk, mv = la._cache[key]
            hot = (risk >= tau) & np.r_[False, risk[:-1] >= tau]
            moving = np.isin(mode, ["go", "slow", "creep", "wait"])
            opens += list(hot[moving & (fmin > 1.5)])
            k = 1
            while k < len(t):
                if fmin[k] < 0.4 <= fmin[k - 1] and mode[k - 1] in ("go", "slow", "creep"):
                    pre = [j for j in range(max(0, k - 20), k + 1) if hot[j]]
                    out["움직이는 사람" if any(mv[max(0, k - 15):k + 1]) else "멈춘 것"].append(t[k] - t[pre[0]] if pre else 0.0)
                    k += 15
                k += 1
        print(f"H={H}({H*0.2:.0f}초) 기준 {tau*100:.0f}%: " + " · ".join(f"{kk} {len(v)}번 0.5초↑ 미리 {np.mean(np.array(v) >= 0.5):.0%}" for kk, v in out.items())
              + f" · 빈 곳 괜히 {np.mean(opens):.1%}", flush=True)
