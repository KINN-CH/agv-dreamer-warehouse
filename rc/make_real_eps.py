#!/usr/bin/env python3
"""실제 차 기록 → 드리머 이어 학습용 에피소드 (11-02). 시뮬레이터 데이터와 같은 형식(ep*.npz: bev, act, term).

정답(term=1): 앞으로 달리던 중 0.35m 안전정지가 걸린 순간 = '그대로 갔으면 부딪혔을 순간'(대리 정답 — 실제 충돌 아님).
  그 순간까지 최대 L칸(8초)을 한 에피소드로, 마지막 칸 term=1. 행동은 실제로 낸 명령(v, w).
부정(term=0): 정답 순간과 그 3초 앞뒤를 뺀 나머지 주행을 L칸씩 자른 것.
학습에 안 쓸 주행(--hold)은 따로 두어 차에 올리기 전 확인용으로 쓴다.

    python3 rc/make_real_eps.py data/rc_real data/rc_real_eps --hold 173 174 175 176 177 178
"""
import argparse
import glob
from pathlib import Path

import numpy as np

L, PRE_GAP = 40, 15                                            # 에피소드 길이 8초 · 정답 앞 3초는 부정에서 뺌
BAD = {"lifted", "cam_stale", "no_gyro", "arrived"}


def events(mode, cmd):
    return [k for k in range(1, len(mode)) if mode[k] == "stop_near" and mode[k - 1] in ("go", "slow", "creep") and cmd[k - 1][0] > 0.05]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--hold", nargs="*", type=int, default=[])
    ap.add_argument("--mirror", action="store_true", help="좌우 뒤집은 장면도 함께 (지도 좌우 · 회전 부호 반대) — 데이터 2배")
    a = ap.parse_args()
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    ep, npos, nneg = 900000, 0, 0
    for f in sorted(glob.glob(str(Path(a.src) / "run_*.npz"))):
        n = int(Path(f).stem.split("_")[1])
        if n in a.hold:
            continue
        z = np.load(f)
        bev, cmd, mode = z["bev"], z["cmd"].astype(np.float32), z["mode"]
        ev = events(mode, cmd)
        used = np.zeros(len(mode), bool)
        for k in ev:
            s = max(0, k - L + 1)
            if k - s + 1 < 10 or any(m in BAD for m in mode[s:k + 1]):
                continue
            term = np.zeros(k - s + 1, np.float32)
            term[-1] = 1.0
            for flip in ((False, True) if a.mirror else (False,)):
                b_, c_ = (bev[s:k + 1, :, ::-1], cmd[s:k + 1] * [1, -1]) if flip else (bev[s:k + 1], cmd[s:k + 1])
                np.savez_compressed(dst / f"ep{ep}.npz", bev=np.ascontiguousarray(b_), act=c_.astype(np.float32), term=term)
                ep, npos = ep + 1, npos + 1
            used[max(0, k - PRE_GAP):k + PRE_GAP] = True
        k = 0
        while k + L <= len(mode):                              # 부정: 정답 근처가 아닌 구간
            seg = slice(k, k + L)
            if not used[seg].any() and not any(m in BAD for m in mode[seg]):
                for flip in ((False, True) if a.mirror else (False,)):
                    b_, c_ = (bev[seg][:, :, ::-1], cmd[seg] * [1, -1]) if flip else (bev[seg], cmd[seg])
                    np.savez_compressed(dst / f"ep{ep}.npz", bev=np.ascontiguousarray(b_), act=c_.astype(np.float32), term=np.zeros(L, np.float32))
                    ep, nneg = ep + 1, nneg + 1
                k += L
            else:
                k += 5
    print(f"정답(부딪혔을 순간) {npos}편 · 부정 {nneg}편 → {dst}  (빼 둔 주행 {a.hold})")


def selftest():
    mode = np.array(["go"] * 30 + ["stop_near"] * 5 + ["go"] * 60)
    cmd = np.tile([0.2, 0.0], (95, 1))
    assert events(mode, cmd) == [30]
    print("selftest ok")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
