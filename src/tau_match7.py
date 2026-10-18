"""v7 (10-16): 모델마다 위험 기준 τ를 '같은 멈춤 비율'로 맞춘다 — 학습 창고 검증 에피소드(v5c 데이터 ep%10==0) 중 충돌 없는 것의
1초마다 판단에서 '앞으로 갈 후보(1.0·0.6·0.3, 2초 고정 행동)가 모두 τ 이상 = 멈춤' 비율이 기준 모델(첫 번째, τ 0.05)과 같아지는 τ.
시험 창고는 쓰지 않는다.   python3 src/tau_match7.py 기준=ckpt 이름=ckpt ...
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_bev  # noqa: E402

CANDS = [(1.0, 0.0), (0.6, 0.0), (0.3, 0.0)]
eps = []
for f in sorted(Path("data/v5c/train").glob("ep*.npz")):
    if int(f.stem[2:]) % 10 == 0:
        z = np.load(f)
        if not z["term"][-1]:
            eps.append((z["bev"], z["act"], z["est"]))
print(f"학습 창고 검증 중 충돌 없는 에피소드 {len(eps)}편", flush=True)
target = None
for spec in sys.argv[1:]:
    name, ck = spec.split("=", 1)
    with contextlib.redirect_stdout(io.StringIO()):
        la = wm_bev.look_from(ck)   # .txt = 앙상블
    mf = []
    for bev, act, est in eps:
        la.reset()
        for i in range(len(bev)):
            la.observe(bev[i], act[i], pose=tuple(float(x) for x in est[i]))
            if i % 5 == 0 and i > 0:
                torch.manual_seed(i)
                mf.append(min(p for p, _ in la.risks(CANDS)))        # 가장 안전한 앞 후보의 위험
    mf = np.array(mf)
    if target is None:
        target = float((mf >= 0.05).mean())
        tau = 0.05
    else:
        tau = float(np.quantile(mf, 1 - target))                      # 멈춤 비율 = target 이 되는 τ
    print(f"{name}: 판단 {len(mf)} · τ 0.05에서 멈춤 {(mf >= 0.05).mean():.2%} → 맞춘 τ {tau:.4f} (멈춤 {(mf >= tau).mean():.2%})", flush=True)
