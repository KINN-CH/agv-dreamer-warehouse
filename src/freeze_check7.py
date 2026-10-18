"""v7 원인 분석 (10-16): 오프라인 '멈춤 경향' — 처음 보는 창고 데이터의 안전한 순간(충돌 없는 에피소드)마다,
속도 후보(1.0·0.6·0.3·0·후진0.3, 2초 고정 행동)의 보정 위험을 계산해 '앞으로 갈 후보가 하나도 τ 미만이 아님(=멈춤)' 비율을 잰다.
앞 통로 장애물 거리(BEV 초록)별로 나눈다. 모델 여럿을 같은 입력으로 비교 → 원인이 움직임 채널인지 새 데이터인지 가른다.
    python3 src/freeze_check7.py 이름=ckpt ... (데이터: data/v5c/unseen/{fc,s101,s102})
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_bev  # noqa: E402

CANDS = [(1.0, 0.0), (0.6, 0.0), (0.3, 0.0), (0.0, 0.0), (-0.3, 0.0)]
BINS = [(0, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 9.1)]
EVERY = 5                                                     # 1초마다 판단 (시간 절약)


def front_dist(bev, half=0.6):
    g = bev[:44, :, 1] > 0
    w = int(round(half / 0.15))
    rows = np.where(g[:, 32 - w:32 + w + 1].any(1))[0]
    return (44 - rows.max()) * 0.15 if len(rows) else 9.0


eps = []
for d in ("fc", "s101", "s102"):
    for f in sorted(Path(f"data/v5c/unseen/{d}").glob("ep*.npz")):
        z = np.load(f)
        if not z["term"][-1]:                                 # 충돌 없이 끝난 에피소드만 = 안전한 순간
            eps.append((f.stem, z["bev"], z["act"], z["est"]))
print(f"충돌 없는 에피소드 {len(eps)}편 (fc·s101·s102)", flush=True)
for spec in sys.argv[1:]:
    name, ck = spec.split("=", 1)
    with contextlib.redirect_stdout(io.StringIO()):
        la = wm_bev.look_from(ck)   # .txt = 앙상블
    rows = []
    for _, bev, act, est in eps:
        la.reset()
        for i in range(len(bev)):
            la.observe(bev[i], act[i], pose=tuple(float(x) for x in est[i]))
            if i % EVERY == 0 and i > 0:
                torch.manual_seed(i)
                r = [p for p, _ in la.risks(CANDS)]
                rows.append((front_dist(bev[i]), r[0], all(p >= 0.05 for p in r[:3])))
    x = np.array(rows)
    out = []
    for a, b in BINS:
        m = (x[:, 0] >= a) & (x[:, 0] < b)
        out.append(f"{a}~{b if b < 9 else '∞'}m {x[m, 2].mean():.1%} ({m.sum()})")
    print(f"{name}: 판단 {len(x)} · 멈춤 비율 전체 {x[:, 2].mean():.1%} · 앞 장애물 거리별 " + " / ".join(out)
          + f" · 1.0m/s 위험 중앙 {np.median(x[:, 1]):.3f}", flush=True)
