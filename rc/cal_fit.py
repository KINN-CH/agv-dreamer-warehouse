#!/usr/bin/env python3
"""보정 주행 결과 → car.json (AGX에서 실행, 10-28). Xavier의 가장 최근 ~/rc/runs/cal_*/cal.npz를 가져와
단계(왼쪽 출력 P)마다 속도 v·회전 속도 w를 재고, P = pwm_min + pwm_per_mps · v 직선과 좌우 비율(right_ratio)을 계산한다.

속도: 앞 카메라 화면 가운데 거리의 감소 속도(앞에 벽이 있을 때 가장 정확) — 없으면 지도 맞추기 이동량.
좌우 비율: 직진인데 왼쪽으로 돌면(w > 0) 오른쪽이 빠른 것 → 비율 × (v − w·track/2) / (v + w·track/2).

    python3 rc/cal_fit.py            # 계산만 보여 줌
    python3 rc/cal_fit.py --apply    # car.json 고치고 Xavier에 복사
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SP = Path("/tmp/claude-1002/-home-ch/b4c31110-3a11-4269-959b-c68c1621ed24/scratchpad")


def slope(t, y):
    return float(np.polyfit(t, y, 1)[0]) if len(t) >= 3 else float("nan")


def fit(rows, levels, cfg, settle=0.6):
    out = []
    for P in levels:
        r = rows[rows[:, 1] == P]
        if len(r) < 5:
            continue
        r = r[r[:, 0] >= r[0, 0] + settle]                       # 출발 가속 구간 제외
        t, yaw, dx, ok, fc = r[:, 0], r[:, 3], r[:, 4], r[:, 6] > 0, r[:, 8]
        v_cam = -slope(t[fc > 0], fc[fc > 0]) if (fc > 0).sum() >= 3 else float("nan")
        v_scan = float(np.median(dx[ok]) / 0.2) if ok.sum() >= 3 else float("nan")
        out.append({"P": P, "v_front": v_cam, "v_scan": v_scan, "w": slope(t, yaw), "n": len(r)})
    good = [o for o in out if np.isfinite(o["v_front"]) and o["v_front"] > 0.02]
    key = "v_front" if len(good) >= 2 else "v_scan"
    pts = [(o[key], o["P"]) for o in out if np.isfinite(o[key]) and o[key] > 0.02]
    res = {"rows": out, "speed_from": key}
    if len(pts) >= 2:
        v, P = np.array(pts).T
        k, m = np.polyfit(v, P, 1)
        res.update(pwm_per_mps=round(float(k)), pwm_min=round(float(m)))
        vm, wm = float(np.mean(v)), float(np.mean([o["w"] for o in out]))
        tr = cfg["track"]
        res["right_ratio"] = round(cfg["right_ratio"] * (vm - wm * tr / 2) / (vm + wm * tr / 2), 3)
        res["v_max_at_255"] = round((255 / max(1.0, cfg["right_ratio"]) - m) / k, 3)   # 오른쪽이 255에 닿는 속도
    return res


def selftest():
    # 진짜 관계 P = 70 + 500 v, 오른쪽이 빨라 왼쪽으로 0.1 rad/s 돌고, 앞 벽이 v로 다가옴
    cfg = {"track": 0.15, "right_ratio": 1.17}
    rows, t = [], 0.0
    for P in (130, 170, 210):
        v = (P - 70) / 500
        for k in range(16):
            rows.append((t, P, P * 1.17, 0.1 * t, v * 0.2, 0, 1, 9, 3.0 - v * t, 300))
            t += 0.2
    r = fit(np.array(rows, float), [130, 170, 210], cfg)
    assert abs(r["pwm_per_mps"] - 500) < 15 and abs(r["pwm_min"] - 70) < 5, r
    assert r["right_ratio"] < 1.17, r
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    d = subprocess.run(["ssh", "xavier", "ls -d ~/rc/runs/cal_* | tail -1"], capture_output=True, text=True).stdout.strip()
    local = SP / Path(d).name
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", f"xavier:{d}/cal.npz", str(local)], check=True)
    z = np.load(local / "cal.npz")
    cfg = json.loads((HERE / "car.json").read_text())
    res = fit(z["rows"], z["levels"].tolist(), cfg)
    print("보정 기록", d)
    for o in res["rows"]:
        print(f"  왼쪽 출력 {o['P']:3.0f}: 속도(앞 거리) {o['v_front']:.3f} · 속도(지도) {o['v_scan']:.3f} m/s · 회전 {o['w']:+.3f} rad/s · {o['n']}칸")
    print("계산 (속도 기준: %s):" % res["speed_from"], {k: v for k, v in res.items() if k not in ("rows", "speed_from")})
    if "--apply" in sys.argv and "pwm_per_mps" in res:
        for k in ("pwm_min", "pwm_per_mps", "right_ratio"):
            cfg[k] = res[k]
        txt = (HERE / "car.json").read_text()
        for k in ("pwm_min", "pwm_per_mps", "right_ratio"):              # 줄 배치를 살려 값만 바꾼다
            import re
            txt = re.sub(rf'"{k}": [0-9.]+', f'"{k}": {res[k]}', txt)
        (HERE / "car.json").write_text(txt)
        subprocess.run(["scp", "-q", str(HERE / "car.json"), "xavier:rc/"], check=True)
        print("car.json 반영 → Xavier 복사")
