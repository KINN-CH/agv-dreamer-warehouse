#!/usr/bin/env python3
"""드리머를 실제 차 기록에 다시 넣어 확인 (11-02). 학습에 안 쓴 주행에서:
  · 다가온 순간(앞 0.4m 안이 된 때)보다 몇 초 앞서 '제 속도 직진' 위험이 기준(10%)을 넘었나 — 미리 알아챘나
  · 앞이 1.5m 넘게 비었을 때 위험이 기준을 넘은 비율 — 괜히 서는 정도
docker 안에서 실행 (torch):  python3 rc/eval_real.py <가중치.pt> <rc_real 폴더> <주행 번호...>
"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "src")]
import wm_bev                                                  # noqa: E402

TAU, NEAR, OPEN = 0.10, 0.4, 1.5


def main(ckpt, src, runs):
    la = wm_bev.Lookahead(Path(ckpt), samples=4)
    leads, opens = [], []
    for n in runs:
        f = glob.glob(str(Path(src) / f"run_{n:03d}_*.npz"))
        if not f:
            continue
        z = np.load(f[0])
        t, bev, cmd, fmin, mode = z["t"] - z["t"][0], z["bev"], z["cmd"], z["fmin"], z["mode"]
        la.reset()
        risk = np.zeros(len(t))
        prev = (0.0, 0.0)
        for k in range(len(t)):
            la.observe(bev[k], prev)
            risk[k] = la.risks([(0.2, 0.0)])[0][0]             # 지금 제 속도로 직진하면 2초 안 충돌 위험
            prev = tuple(cmd[k])
        moving = np.isin(mode, ["go", "slow", "creep", "wait"])
        opens += list(risk[moving & (fmin > OPEN)] >= TAU)
        k = 1
        while k < len(t):                                      # 다가온 순간마다: 그 전 3초 안에 위험이 처음 기준을 넘은 시점
            if fmin[k] < NEAR <= fmin[k - 1] and mode[k - 1] in ("go", "slow", "creep"):
                pre = [j for j in range(max(0, k - 15), k + 1) if risk[j] >= TAU]
                leads.append(t[k] - t[pre[0]] if pre else 0.0)
                k += 15
            k += 1
        print(f"run_{n}: 다가온 순간 {sum(1 for _ in leads)}개까지 누적 · 이 주행 위험 중앙 {np.median(risk) * 100:.1f}%", flush=True)
    leads = np.array(leads)
    print(f"== {Path(ckpt).parent.name}/{Path(ckpt).name}: 다가온 순간 {len(leads)}개 · 미리 알아챔(0.5초 이상 앞서) {np.mean(leads >= 0.5):.0%} · "
          f"평균 {leads.mean():.2f}초 앞서 · 빈 곳(앞 {OPEN}m↑)에서 괜히 위험 {np.mean(opens):.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
