#!/usr/bin/env python3
"""배포 전 전체 점검 (11-02). 하나라도 실패하면 배포하지 않는다:  python3 rc/check_all.py [--runs 기록폴더들이 있는 곳]
1 설정  2 바퀴 출력(23,100 조합)  3 비켜 가기 좌우  4 벽 판정(가운데 맞추기)  5 등속 예측(멈춘 벽은 움직임 아님)  6 도착 판정  7 자체 검사"""
import glob, json, math, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import car                                                     # noqa: E402
ok = True


def check(name, cond, info=""):
    global ok
    print(("  통과 " if cond else "  실패 ") + name + (f" — {info}" if info else ""))
    ok &= bool(cond)


C = car.CFG
print("1 설정")
roles = {c["role"]: c["serial"] for c in C["cams"]}
check("카메라 좌우 (11-02 손 가리기 시험)", roles == {"front": "936322072217", "left": "117222250968", "right": "046122250128"}, str(roles))
check("자이로 카메라", C["gyro_serial"] == "046122250128")
check("바퀴 간격 0.17", abs(C["track"] - 0.17) < 1e-6)
check("직진 세기 (11-02 모의실험으로 고른 값)", C["trim_kp"] == 12.0 and C["lane_k"] == 0.6 and C["steer_damp"] == 0.5, f"{C['trim_kp']} {C['lane_k']} {C['steer_damp']}")
check("트림 범위 ±20 · 배우기 끔 (11-02: 흔들리는 순간을 배워 조향을 상쇄)", C["trim_max"] == 20.0 and C["trim_ki"] == 0.0)
check("등속 예측 켬 · 여유 0.3m", C["use_cv"] is True and C["cv_margin"] == 0.3)
check("차 크기 = 실제 RC카 (모델 설정 body_front 0.15)", abs(car.AGV_FRONT - 0.15) < 1e-6, f"{car.AGV_FRONT} — AGX는 ~/rc/models/rc1/config.json 필요")
check("비켜 가기 2초 · 앞 1.3m 안에 무언가 있을 때만 (11-03 run_190: 1.05m에 선 사람 앞에서 7초 그냥 대기)", C["bypass_after_s"] == 2.0 and C["bypass_near"] == 1.3 and 'fmin < CFG["bypass_near"]' in (HERE / "car.py").read_text())
check("주행 시간 제한 없음 (버튼으로 끔)", C["max_run_s"] == 0)
src = (HERE / "car.py").read_text()
check("카메라 하나라도 없거나 멈추면 출발 금지", 'if missing or bad:' in src and 'self.rig.gyro_wall > 1.0' in src)
check("주행 중 어느 카메라든 멈추면 정지", 'stale = self.rig.stale()' in src and 'if stale:' in src)
check("모델 rc2 wm_3000 · 2초 앞보기 · 위험 기준 7% (11-03 저녁 3초·10%는 판단 주기 0.27초로 느려져 사람에 부딪힘 → 되돌림)", C["ckpt"].endswith("rc2/wm_3000.pt") and C["tau"] == 0.07 and C["horizon"] == 10 and 'wm_bev.H = CFG.get("horizon", 10)' in src)
check("속도는 월드모델만: 비상 정지 0.25m · 빈 거리 감속 끔 (11-03 run_185: 0.15m는 다리에 닿음)", C["stop_dist"] == 0.25 and C["geo_slow"] is False)
check("드리머가 세우면 앞 1.3m가 빌 때까지 기다림 (11-03 run_185: 위험이 잠깐 내려가 사람에게 다시 출발)", 'if last_mode == "wait" and mode != "wait" and fmin < CFG["bypass_near"]' in src)
check("기본 판단 방식 = 월드모델 + 등속 예측 (11-03 저녁 사용자)", 'order = ["wm", "wm_only", "rule", "collect"]' in src and 'else "wm"  ' in src and C["use_cv"] is True)
check("월드모델만 모드에서는 등속 예측 계산 안 함", 'ctrl in ("wm", "collect")' in src and '"wm_only"' in src)
check("데이터 수집 모드: 판단 끄고 0.35m 안전정지는 유지", 'if ctrl == "collect":' in src and 'if mode in ("go", "slow", "creep") and fmin < CFG["stop_dist"]' in src)
check("위험은 두 칸 연속(또는 15%↑)일 때만 (11-03 run_190 움찔움찔)", "hot = [a and (b or r >= CFG[\"tau_urgent\"])" in src and C["tau_urgent"] == 0.15)
check("레이저 300mW (11-03 저녁 사용자, 기본 150)", C.get("laser_power") == 300 and "rs.option.laser_power" in src)
trim = json.loads((HERE / "trim.json").read_text()) if (HERE / "trim.json").exists() else {}
print("2 바퀴 출력")


class U(car.Uno):
    def __init__(self):
        self.moving, self.kick_until = True, 0.0

    def send(self, line):
        pass


u, neg, low, zero, mx, n = U(), 0, 0, 0, 0, 0
for v in np.arange(0.011, 0.21, 0.004):
    for w in np.arange(-0.8, 0.81, 0.05):
        for tr in (-20, -10, -5, 0, 5, 10, 20):
            for kick in (False, True):
                u.moving, u.kick_until = not kick, 0.0
                p = u.drive(float(v), float(w), 0.0, tr)
                n += 1
                pos = [q for q in p if q > 0]
                neg += min(p) < 0
                zero += not pos
                low += bool(pos) and min(pos) < C["pwm_floor"]
                mx = max(mx, max(p))
check(f"전진 {n}조합: 역회전 0 · 도는 바퀴 110 이상 · 최대 ≤255", neg == 0 and zero == 0 and low == 0 and mx <= 255, f"역회전 {neg} 정지 {zero} 110미만 {low} 최대 {mx}")
check("후진은 두 바퀴 뒤로", all(q < 0 for q in u.drive(-0.15, 0.0, 0.0, 1.0)))
check("제자리 왼쪽 회전 = 왼 뒤·오 앞", (lambda p: p[0] < 0 < p[1])(u.drive(0.0, 0.8, 0.0, 0.0)))
rc = car.RateCtl.__new__(car.RateCtl)
rc.boost, rc.slow_n, rc.trim, rc.w_prev = 0.0, 0, {"fwd": 0.0, "back": 0.0}, None
for _ in range(25):
    _, b, _ = rc.step(0.0, 0.8, 0.0, 0.2)                     # 끼어서 안 도는 5초
b_stuck = b
rc.step(0.2, 0.0, 0.0, 0.2)                                    # 직진 한 칸
_, b_next, _ = rc.step(0.0, 0.8, 0.0, 0.2)                    # 다음 회전 시작
check("제자리 회전 출력 상한 140 · 다음 회전은 처음부터", C["spin_pwm"] + b_stuck <= 140 and b_next == 0.0, f"끼었을 때 {C['spin_pwm'] + b_stuck:.0f} · 다음 시작 {C['spin_pwm'] + b_next:.0f}")
print("3 비켜 가기 좌우 (넓은 쪽으로)")
F = car.AGV_FRONT
xs = np.arange(-0.3, F + 1.5, 0.03)
feet = np.array([(F + 0.2 + a, b) for a in (0, 0.05, 0.1) for b in (-0.05, 0, 0.05, 0.1)])
wide = np.radians(np.arange(-120, 121, 5))
half = car.body_box()[2] + C["side_margin"]
cc = car.Car.__new__(car.Car)
cc.side_blind = {1: False, -1: False}
for yl, yr, want in ((0.55, -1.4, -1), (1.4, -0.55, 1)):
    pts = np.r_[np.c_[xs, np.full(len(xs), yl)], np.c_[xs, np.full(len(xs), yr)], feet]
    e = cc.escape(pts, wide, 0.0, 0.0, half, 0.0, allow_back=False)
    check(f"왼 벽 {yl}m · 오른 벽 {-yr}m → {'오른쪽' if want < 0 else '왼쪽'}", np.sign(e["target"]) == want, f"{math.degrees(e['target']):+.0f}°")
cc.side_blind = {1: False, -1: True}
pts = np.r_[np.c_[xs, np.full(len(xs), 1.4)], feet]
e = cc.escape(pts, wide, 0.0, 0.0, half, 0.0, allow_back=False)
check("오른쪽 카메라 까맘 → 오른쪽으로 안 돎", e["target"] >= 0, f"{math.degrees(e['target']):+.0f}°")
print("4 벽 판정 (가운데 맞추기)")
wall = np.c_[xs, np.full(len(xs), 0.4)]
person = np.array([(F + 0.3 + a, -0.5 + b) for a in (0, 0.05) for b in (0, 0.05)])
check("왼쪽 0.4m 벽 = 왼쪽", abs(car.side_wall(wall, 1, 1.2) - 0.4) < 0.08 and car.side_wall(wall, -1, 1.2) == 1.2)
check("오른쪽 사람 발은 벽 아님", car.side_wall(person, -1, 1.2) == 1.2)
print("5 등속 예측: 멈춘 벽으로 다가가도 움직임 아님")
trk = car.Tracker()
movers = 0
for k in range(30):                                            # 차가 0.2m/s로 앞 벽·옆 기둥으로 다가감
    x = 0.04 * k
    obs = np.r_[np.c_[np.full(20, 3.0 - x), np.linspace(-0.5, 0.5, 20)], np.array([[1.5 - x, 0.6], [1.55 - x, 0.6]])]
    fl = np.array([(a, b) for a in np.arange(0.4, 2.9, 0.1) for b in np.arange(-0.5, 0.55, 0.1)])
    img = car.bev(obs, fl)
    tr = trk.update(img, (x, 0.0, 0.0), 0.2 * k, 0.0)
    movers += sum(1 for t in tr if np.hypot(*t["v"]) > C["cv_min_speed"] and t["n"] >= C["cv_min_n"])
check("벽·기둥으로 다가가는 30칸 동안 움직이는 물체 0", movers == 0, f"{movers}")
print("6 방향 제어 흔들림 (기록으로 맞춘 회전 모형, 지연·반응 세기를 나쁘게 한 5가지 조건)")
a_, b0, b1, b2, c_ = np.load(HERE / "plant_1102.npy")


def sim(kp, lk, dp, extra, gain, h0=30.0, T=24.0):
    h, r, w, buf, hs = math.radians(h0), 0.0, 0.0, [0.0] * (3 + extra), []
    for _ in range(int(T / 0.2)):
        wd = float(np.clip(-lk * h - dp * r, -C["w_max"], C["w_max"]))
        w = float(np.clip(wd, w - C["dw_max"], w + C["dw_max"]))
        tr = float(np.clip(kp * (w - r), -C["trim_max"], C["trim_max"]))
        buf = [45 * w + 2 * tr] + buf[:-1]
        d = buf[extra:extra + 3]
        r = a_ * r + gain * (b0 * d[0] + b1 * d[1] + b2 * d[2]) + c_
        h += r * 0.2
        hs.append(math.degrees(h))
    return max(abs(x) for x in hs[len(hs) // 2:])


worst = max(sim(C["trim_kp"], C["lane_k"], C["steer_damp"], e, g) for e, g in ((0, 1.0), (1, 1.0), (0, 1.5), (1, 1.5), (2, 1.0)))
check("30° 틀어진 뒤 12초 후 흔들림 최악 10° 미만", worst < 10, f"{worst:.1f}° (예전 값 kp25·1.2·감쇠0 은 42°)")
print("7 자체 검사")
r = subprocess.run([sys.executable, str(HERE / "car.py"), "--selftest"], capture_output=True, text=True)
check("car.py --selftest", "selftest ok" in r.stdout, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
print("전체", "통과 — 배포해도 됨" if ok else "실패 — 배포하지 말 것")
sys.exit(0 if ok else 1)
