"""v7 원인 분석 집계 (10-16): diag7 재실행 pkl 전부를 세 모델(v5c · v6a 움직임 채널만 · v6b 움직임+새 데이터)에 같은 입력으로 넣어
판단마다 '멈춤·후진을 고르나'를 비교. 판단마다 앞 장애물 거리(BEV 초록)·움직이는 물체까지 거리(gap)도 함께."""
import contextlib
import glob
import gzip
import io
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.expanduser("~/agv"))
from replay7 import SPEEDS, choose, replay  # noqa: E402

H = os.path.expanduser("~/agv")
M = {"v5c": open(f"{H}/wm_bev_v5c.best").read().strip(), "v6a": f"{H}/wm_v6/v6_motion/wm_30000.pt", "v6b": f"{H}/wm_v6/v6b_motion/wm_22000.pt"}


def front_dist(bev, half=0.6):
    """BEV 초록(장애물)에서 AGV 앞 통로(좌우 half m) 가장 가까운 칸까지 거리 m (없으면 9)."""
    g = bev[:44, :, 1] > 0
    c0, w = 32, int(round(half / 0.15))
    rows = np.where(g[:, c0 - w:c0 + w + 1].any(1))[0]
    return (44 - rows.max()) * 0.15 if len(rows) else 9.0


stop = lambda r: (choose(r) or 0) <= 0
agg = defaultdict(lambda: defaultdict(int))
feat = defaultdict(list)
for f in sorted(glob.glob(f"{H}/*/eval5_diag7_*/*_vis.pkl.gz") + glob.glob(f"{H}/wh/*/eval5_diag7_*/*_vis.pkl.gz")):
    run = f.split("eval5_diag7_")[1].split("/")[0]
    d = pickle.load(gzip.open(f))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        R = {m: replay(d, c)[0] for m, c in M.items()}
    idx = [w["i"] for w in d["wmlog"]]
    S = {m: np.array([stop(R[m][i][1]) for i in idx]) for m in M}
    res = "도착" if d.get("arrived") and not d.get("contact") else ("충돌" if d.get("contact") else "시간초과")
    who = run.rsplit("_", 1)[1]
    print(f"{run:28s} {res} {d.get('time_s')}s · 판단 {len(idx)} · 멈춤·후진 고름 " + " · ".join(f"{m} {S[m].sum()}" for m in M)
          + f" · v6b만 멈춤 {int((S['v6b'] & ~S['v5c']).sum())} · v5c만 멈춤 {int((S['v5c'] & ~S['v6b']).sum())}", flush=True)
    for m in M:
        agg[who][m] += int(S[m].sum())
    agg[who]["n"] += len(idx)
    for k, i in enumerate(idx):
        tag = "v6b만" if S["v6b"][k] and not S["v5c"][k] else ("v5c만" if S["v5c"][k] and not S["v6b"][k] else ("둘 다" if S["v5c"][k] else "둘 다 감"))
        feat[tag].append((front_dist(d["bev"][i]), float(d["gap"][i]), float(d["act"][i][0]), S["v6a"][k]))
print("\n[모은 것] 누가 몰던 주행 → 판단 수, 모델별 멈춤·후진을 고른 판단")
for who, a in agg.items():
    print(f"  {who} 주행: 판단 {a['n']} · " + " · ".join(f"{m} {a[m]} ({a[m] / a['n']:.0%})" for m in M))
print("\n[갈린 판단의 상황] 앞 통로 장애물 거리 · 움직이는 물체까지 거리 · 그때 속도 (중앙값) · v6a도 멈춤")
for tag in ("v6b만", "v5c만", "둘 다", "둘 다 감"):
    x = np.array(feat[tag]) if feat[tag] else np.zeros((0, 4))
    if len(x):
        print(f"  {tag}: {len(x)}번 · 앞 장애물 {np.median(x[:, 0]):.2f}m · 움직이는 물체 {np.median(x[:, 1]):.2f}m · 속도 {np.median(x[:, 2]):.2f}m/s"
              f" · 움직이는 물체 2m 밖 {np.mean(x[:, 1] > 2):.0%} · v6a도 멈춤 {np.mean(x[:, 3]):.0%}")
