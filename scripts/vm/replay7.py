"""v7 원인 분석 (10-16): --dump-data로 저장한 주행 입력(BEV·행동·위치·후보)을 여러 모델에 똑같이 넣어 후보별 위험을 다시 계산.
주행 경로가 갈라진 탓인지, 같은 입력에서도 모델이 다르게 보는지를 가른다.
    python replay7.py <*_vis.pkl.gz> <이름=ckpt> ... → 판단마다 모델별 (보정 전 위험, 보정 후 위험, 고른 속도)
"""
import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [os.path.expanduser("~/agv/src"), os.path.expanduser("~/agv/isaac")]
import wm_bev  # noqa: E402

SPEEDS = (1.0, 0.6, 0.3, 0.0, -0.3)


def choose(risk, tau=0.05):                                   # nav.choose_speed와 같은 규칙: 위험 τ 미만 중 가장 빠른 속도
    ok = [s for s, p in zip(SPEEDS, risk) if p < tau]
    return max(ok) if ok else None


def replay(d, ckpt, samples=32):
    la = wm_bev.Lookahead(Path(ckpt), samples=samples)
    cal, la.calib = la.calib, None                            # 보정 전 값을 받고, 보정은 따로
    out = {}
    for w in d["wmlog"]:
        i = w["i"]
        la.observe(d["bev"][i], d["act"][i], pose=tuple(float(x) for x in d["est"][i]))
        torch.manual_seed(i)
        raw = np.array([r for r, _ in la.risks(np.asarray(w["cands"])[:len(SPEEDS)])])
        out[i] = (raw, np.asarray(wm_bev.calibrated(raw, cal)))
    return out, cal


if __name__ == "__main__":
    d = pickle.load(gzip.open(sys.argv[1]))
    models = dict(a.split("=", 1) for a in sys.argv[2:])
    R = {m: replay(d, c) for m, c in models.items()}
    logged = {w["i"]: np.array(w["risk"][:len(SPEEDS)]) for w in d["wmlog"]}
    print(sys.argv[1].split("/")[-2], "결과:", {k: d.get(k) for k in ("arrived", "contact", "hit", "time_s")}, "· 판단", len(logged))
    for m, (o, cal) in R.items():
        cal_ = np.array([o[i][1] for i in logged]); raw = np.array([o[i][0] for i in logged])
        stop = sum(choose(o[i][1]) in (None, 0.0) or (choose(o[i][1]) or 0) < 0 for i in logged)
        print(f"  {m}: 보정 {np.round(cal, 3).tolist()} · 1.0m/s 위험 중앙 보정 전 {np.median(raw[:, 0]):.3f} / 보정 후 {np.median(cal_[:, 0]):.3f}"
              f" · 정지·후진을 고른 판단 {stop}/{len(logged)}")
    m0 = next(iter(R))
    rep = np.array([R[m0][0][i][1] for i in logged]); lg = np.array(list(logged.values()))
    print(f"  재현 확인 ({m0} 다시 계산 vs 주행 중 기록, 1.0m/s 위험 상관) {np.corrcoef(rep[:, 0], lg[:, 0])[0, 1]:.3f}")
