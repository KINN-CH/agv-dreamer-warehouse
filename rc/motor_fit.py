#!/usr/bin/env python3
"""모터 특성 측정 → car.json "motor_table" (AGX에서 실행, 10-29).
Xavier의 가장 최근 ~/rc/runs/cal_run_*/motor.npz (버튼 두 번)를 가져와, 좌우 같은 출력 P로 전진·후진했을 때
  · 자이로 회전 속도 ω (좌우가 얼마나 어긋나 휘나)
  · 앞 카메라 벽 거리의 변화 = 실제 속도 v
를 재고, 똑바로 가려면 오른쪽에 곱할 비율 = v_왼/v_오 = (v − ω·b/2)/(v + ω·b/2) (b = 바퀴 간격)과 출력↔속도 표를 만든다.

    python3 rc/motor_fit.py            # 계산만 보여 줌
    python3 rc/motor_fit.py --apply    # car.json에 넣고 Xavier에 복사
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SP = Path("/tmp/claude-1002/-home-ch/b4c31110-3a11-4269-959b-c68c1621ed24/scratchpad")
SETTLE = 0.4                                                    # 출발 가속 구간은 뺀다 (초)


def fit(rows, segs, track):
    """rows: (t, seg, pwm, yaw, front_center, fmin, nfloor). 반환 표 + 구간별 측정."""
    out, meas = {"fwd_ratio": [], "back_ratio": [], "fwd_speed": [], "back_speed": []}, []
    for si, name in enumerate(segs):
        kind, P = name.split(":")
        P = int(P)
        r = rows[rows[:, 1] == si]
        if len(r) < 5:
            continue
        r = r[r[:, 0] >= r[0, 0] + SETTLE]
        t, yaw, fc = r[:, 0], np.unwrap(r[:, 3]), r[:, 4]
        w = float(np.polyfit(t, yaw, 1)[0]) if len(t) >= 3 else float("nan")
        ok = fc > 0
        v = -float(np.polyfit(t[ok], fc[ok], 1)[0]) if ok.sum() >= 4 else float("nan")   # 벽에 다가가면 거리 감소 = 전진(+)
        meas.append({"kind": kind, "P": P, "w": round(w, 3), "v": round(v, 3)})
        if kind in ("vfwd", "vback") and np.isfinite(v) and abs(v) > 0.02:   # 검증: 지금 표로 직진했는데 남은 휨 → 오른쪽 비율에 곱할 값
            out.setdefault("verify", {})[kind[1:]] = {"w": round(w, 3), "v": round(v, 3),
                                                     "mult": round((v - w * track / 2) / (v + w * track / 2), 3)}
        if kind in ("fwd", "back") and np.isfinite(v) and abs(v) > 0.02:   # rturn·lturn은 표에 안 넣고 보여 주기만
            g = (v - w * track / 2) / (v + w * track / 2)
            if 0.5 < g < 2.0:
                out[kind + "_ratio"].append([P, round(g, 3)])
                out[kind + "_speed"].append([P, round(abs(v), 3)])
    for k in ("fwd_speed", "back_speed"):                       # 출력이 크면 속도도 커야 한다 (측정 흔들림 정리)
        if out[k]:
            a = np.array(sorted(out[k]), float)
            a[:, 1] = np.maximum.accumulate(a[:, 1])
            out[k] = a.round(3).tolist()
    for k in ("fwd_ratio", "back_ratio"):
        out[k] = sorted(out[k])
    spins = [m for m in meas if m["kind"] in ("ccw", "cw") and np.isfinite(m["w"])]
    turning = sorted(m["P"] for m in spins if abs(m["w"]) >= 0.5)
    out["spin_min_pwm"] = turning[0] if turning else None       # 제자리에서 확실히 도는(0.5rad/s↑) 가장 작은 출력
    return out, meas


def selftest():
    # 오른쪽이 10% 빠른 차 (전진에서 왼쪽으로 휨): 비율 ≈ 0.91, 속도 표가 출력과 함께 커져야 한다
    track, rows, segs, t = 0.17, [], [], 0.0
    for si, (kind, P) in enumerate([("fwd", 120), ("back", 120), ("fwd", 200), ("back", 200), ("ccw", 200)]):
        segs.append(f"{kind}:{P}")
        vl = (P - 60) / 600 * (1 if kind == "fwd" else -1)
        vr = vl * 1.1
        if kind == "ccw":
            vl, vr = -0.1, 0.1
        v, w = (vl + vr) / 2, (vr - vl) / track
        for k in range(15):
            tt = k * 0.1
            rows.append((t + tt, si, P, w * tt, 2.0 - v * tt if kind != "ccw" else 2.0, 1.0, 300))
        t += 2.0
    out, meas = fit(np.array(rows), segs, track)
    assert abs(out["fwd_ratio"][0][1] - 1 / 1.1) < 0.02 and abs(out["back_ratio"][0][1] - 1 / 1.1) < 0.02, out
    assert out["fwd_speed"][1][1] > out["fwd_speed"][0][1] and out["spin_min_pwm"] == 200, out
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    d = subprocess.run(["ssh", "xavier", "ls -d ~/rc/runs/cal_run_[0-9][0-9][0-9]_*/motor.npz | sort | tail -1 | xargs dirname"], capture_output=True, text=True).stdout.strip()
    local = SP / Path(d).name
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", f"xavier:{d}/motor.npz", str(local)], check=True)
    z = np.load(local / "motor.npz")
    cfg = json.loads((HERE / "car.json").read_text())
    out, meas = fit(z["rows"], z["segs"].tolist(), cfg["wheel_track_m"])
    print("측정", d)
    for m in meas:
        print(f"  {m['kind']:4s} 출력 {m['P']:3d}: 회전 {m['w']:+.3f} rad/s · 속도 {m['v']:+.3f} m/s")
    print("표:", json.dumps(out, ensure_ascii=False))
    old = cfg.get("motor_table") or {}
    for d in ("fwd", "back"):                                   # 반복 보정: 검증이 있으면 '지금 표 × 남은 휨 보정'이 같은 출력 비율보다 직접적
        ver = out.get("verify", {}).get(d)
        if ver and old.get(d + "_ratio"):
            print(f"  검증 {d}: 남은 휨 {np.degrees(ver['w']):+.1f}°/s ({np.degrees(ver['w']) / max(abs(ver['v']), 1e-3):+.0f}°/m) → 오른쪽 비율 × {ver['mult']}")
            out[d + "_ratio"] = [[p_, round(g_ * ver["mult"], 3)] for p_, g_ in old[d + "_ratio"]]
        elif not out[d + "_ratio"] and old.get(d + "_ratio"):
            out[d + "_ratio"] = old[d + "_ratio"]
        if not out[d + "_speed"] and old.get(d + "_speed"):
            out[d + "_speed"] = old[d + "_speed"]
    out.pop("verify", None)
    print("적용할 표:", json.dumps(out, ensure_ascii=False))
    if "--apply" in sys.argv:
        txt = (HERE / "car.json").read_text()
        txt = re.sub(r'"motor_table": (null|\{[^{}]*\})', '"motor_table": ' + json.dumps(out), txt)
        if out["spin_min_pwm"]:
            txt = re.sub(r'"spin_pwm": [0-9]+', f'"spin_pwm": {out["spin_min_pwm"]}', txt)
        (HERE / "car.json").write_text(txt)
        json.loads(txt)
        subprocess.run(["scp", "-q", str(HERE / "car.json"), "xavier:rc/"], check=True)
        subprocess.run(["ssh", "xavier", 'for p in $(pgrep -f "^python3 car.py"); do kill $p; done; sleep 2; cd ~/rc && (nohup python3 car.py >> ~/rc/runs/car.log 2>&1 &)'], check=False)
        print("car.json 반영 → Xavier 복사 · 주행 프로그램 다시 시작 (약 1~2분 뒤 준비)")
