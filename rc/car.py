#!/usr/bin/env python3
"""RC카 실제 주행·수집 (Xavier NX, 2026-10-28) — 깊이 카메라 3대(앞·왼·오) → 2D 지도(BEV) → Dreamer v5c 위험 → (v, w) → UNO.

시뮬레이터와 같은 축척(칸 0.15m, 64×64, 기준점 44번째 줄)으로 지도를 만든다. RC카 앞 범퍼를 AGV 앞면(기준점 앞 0.398m)에
맞추므로 모델은 RC카를 AGV 크기(폭 0.66m)로 본다 — 실제보다 크게 보는 쪽(보수적). 축척을 줄이면 사람 속도가 학습 범위를 넘는다.
자기 움직임: 회전 = D455 자이로, 이동 = 앞뒤 지도의 장애물 점 맞추기(위상 상관), 실패하면 명령값.
등속 예측(cv)은 첫 수집에서는 계산·기록만 하고 판단에 쓰지 않는다 (car.json "use_cv").

UNO 리셋 버튼 (누를 때마다 UNO가 재부팅하며 "RC ready"를 보낸다, 리셋 순간 모터도 멈춤):
  서 있을 때 한 번 → 주행 · 2초 안에 두 번 → 보정 주행 · 달리는 중 한 번 → 바로 정지.
보정 주행: 10초 직진 — 출력 3단계 × 3.3초, 카메라·자이로로 속도·휨을 기록 (D2 점퍼를 GND에 꽂거나 빼도 시작)
           (~/rc/runs/cal_<시각>/cal.npz) → AGX에서 rc/cal_fit.py로 출력↔속도·좌우 비율을 계산해 car.json에 넣는다.
주행 시작 직후 1초 정지: 바닥면으로 카메라 높이·기울기와 자이로 영점을 맞춘다. 들어 올리면(바닥이 안 보이면) 정지.
기록: ~/rc/runs/<시각>/chunk_NNN.npz (0.2초마다 깊이 3장·BEV·자세·명령·후보별 위험) + calib.json.

    python3 car.py              # 대기 → 버튼으로 주행/정지 반복 (부팅 시 crontab으로 자동 실행, 죽으면 3초 뒤 다시 켬)
    python3 car.py --check      # 카메라·자이로·바닥 보정·UNO·모델 속도 점검 (차는 안 움직임)
    python3 car.py --selftest   # 하드웨어 없이 지도·자기 움직임·후보 선택 자체 검사
"""
import argparse
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGV = HERE / "agv"                                     # Xavier: ~/rc/agv/{src,isaac,third_party} (AGX에선 저장소 루트)
if not (AGV / "src").exists():
    AGV = HERE.parent
sys.path[:0] = [str(AGV / "src"), str(AGV / "isaac")]

N, CELL, ROW0 = 64, 0.15, 44                          # src/wm_bev.py · isaac/nav.py와 같음

RANGE = 5.0
CFG = json.loads((Path(__file__).resolve().parent / "car.json").read_text())
# 장애물 높이: 시뮬레이터(창고 AGV)는 바닥 위 0.1~1.0m. RC카는 키가 작아 책상 상판 밑을 지나가고, 의자 바퀴·책상 다리 받침(3~8cm)에
# 걸린다 → 바닥 위 4cm ~ 차 높이+여유 (10-28 실내 주행: 왼쪽으로 꺾다 책상 밑으로 들어가 낮은 다리에 걸림)
Z_OBS, Z_FLOOR = tuple(CFG["obs_z"]), CFG["floor_z"]
# 기준점 → 앞면: 모델이 학습한 차의 값 (창고 AGV v5c 0.398 · RC카로 이어 학습한 모델 0.15 — 모델 config.json의 body_front)
_mcfg = Path(CFG["ckpt"]).expanduser().parent / "config.json"
AGV_FRONT = json.loads(_mcfg.read_text()).get("body_front", 0.398) if _mcfg.exists() else 0.398
DT = 0.2


# ---------- 깊이 → 차 기준 점 ----------
def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


# 광학 좌표(x 오른쪽, y 아래, z 앞) → 카메라 몸 좌표(앞, 왼, 위)
OPT2BODY = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


class Cam:
    """카메라 하나의 장착 자세: 몸 좌표 → 차 좌표(기준점 원점, x 앞, y 왼, z 바닥 위). tilt(R)·높이는 바닥 보정으로."""

    def __init__(self, c):
        self.role, self.serial = c["role"], c["serial"]
        self.yaw, self.flip = math.radians(c["yaw_deg"]), c.get("upside_down", False)
        # 위치: 앞 범퍼 중심 기준 (뒤로 m, 왼쪽 m) → 기준점 기준
        self.t = np.array([AGV_FRONT - c["back_from_bumper"], c["left_of_center"], c.get("height", 0.15)])
        self.R_tilt = np.eye(3)                                     # 바닥 보정으로 정함 (몸 좌표의 기울기)
        self.rays = None

    def base(self):
        F = rot("x", math.pi) if self.flip else np.eye(3)          # 뒤집어 단 카메라: 앞 축으로 180° 돌림
        return F @ OPT2BODY

    def set_intrinsics(self, w, h, fx, fy, cx, cy, step):
        u, v = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
        self.rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3)
        self.step = step

    def body_points(self, depth_m):
        d = depth_m[::self.step, ::self.step].reshape(-1)
        ok = (d > 0.1) & (d < RANGE)
        return (self.rays[ok] * d[ok, None]) @ self.base().T          # 몸 좌표 (앞, 왼, 위), 카메라 원점

    def car_points(self, depth_m):
        p = self.body_points(depth_m) @ self.R_tilt.T
        return p @ rot("z", self.yaw).T + self.t


def fit_floor(p):
    """몸 좌표 점에서 바닥면 → (R_tilt, 높이). 아래쪽 점으로 평면을 맞추고, 잔차 큰 점을 버리며 3번 반복."""
    q = p[(p[:, 2] < -0.03) & (np.hypot(p[:, 0], p[:, 1]) < 3.0)]
    if len(q) < 200:
        return None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):                                               # RANSAC: 점 3개 평면 중 1.5cm 안 점이 가장 많은 것
        a3 = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(a3[1] - a3[0], a3[2] - a3[0])
        if np.linalg.norm(n) < 1e-9 or abs(n[2]) < 0.8 * np.linalg.norm(n):   # 바닥은 대략 수평 (±37° 안)
            continue
        inl = np.abs((q - a3[0]) @ (n / np.linalg.norm(n))) < 0.015
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 100:
        return None
    q = q[best]
    A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
    coef, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)                 # z = a x + b y + c (안쪽 점으로 다듬기)
    a, b, c = coef
    n = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1)         # 위쪽 법선
    h = -c / math.sqrt(a * a + b * b + 1)                                 # 카메라 높이
    v = np.cross(n, [0, 0, 1.0])                                          # n → 위(z)로 돌리는 최소 회전
    s, cth = np.linalg.norm(v), n[2]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K * ((1 - cth) / (s * s) if s > 1e-9 else 0)
    return R, float(h)


_I, _J = np.mgrid[0:N, 0:N]
CELL_XY = np.stack([(ROW0 - _I - 0.5) * CELL, (N / 2 - _J - 0.5) * CELL], -1)   # 칸 중심 (앞, 왼) m


def free_space(views, bin_deg=2.0):
    """카메라마다 시선 방향별로 '보인 바닥의 가장 먼 거리'와 '가장 가까운 장애물' 중 짧은 쪽까지를 빈 공간으로 (64, 64) bool.
    views = [(카메라 xy, 장애물 xy, 바닥 xy)]. 시뮬레이터는 바닥 점이 빽빽해 '보이는 바닥'이 넓게 칠해지는데, 실제 깊이는
    낮은 카메라·먼 바닥 잡음 때문에 바닥 점이 듬성듬성하다 (10-28: 바닥 칸 시뮬 1,170 대 실제 230) → 시선 사이를 채운다."""
    free = np.zeros((N, N), bool)
    nb = int(360 / bin_deg)
    for c, o, f in views:
        if len(f) == 0:
            continue
        def polar(xy):
            d = xy - c
            return ((np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360) / bin_deg).astype(int) % nb, np.hypot(d[:, 0], d[:, 1])
        bf, rf = polar(f)
        reach = np.zeros(nb)
        np.maximum.at(reach, bf, rf)                                   # 방향별 보인 바닥의 가장 먼 거리
        if len(o):
            bo, ro = polar(o)
            block = np.full(nb, np.inf)
            np.minimum.at(block, bo, ro)
            reach = np.minimum(reach, block - CELL)                    # 장애물 바로 앞까지만
        bc, rc = polar(CELL_XY.reshape(-1, 2))
        free |= (rc < reach[bc]).reshape(N, N)
    return free


def bev(obs, floor, free=None):
    """차 기준 점 → (64, 64, 3) uint8. R = 0(v5c는 R 끔), G = 장애물, B = 바닥(+ 빈 공간). nav.bev와 같은 칸 배치."""
    out = np.zeros((N, N, 3), np.uint8)
    if free is not None:
        out[..., 2][free] = 255
    for xy, ch in ((floor, 2), (obs, 1)):
        if len(xy):
            r = np.floor(ROW0 - xy[:, 0] / CELL).astype(int)
            q = np.floor(N / 2 - xy[:, 1] / CELL).astype(int)
            ok = (r >= 0) & (r < N) & (q >= 0) & (q < N)
            out[r[ok], q[ok], ch] = 255
    return out


def split(p, body, origin=(AGV_FRONT, 0.0)):
    """차 기준 점 → (장애물 xy, 바닥 xy). 차체 안 점은 뺀다. body = (뒤 x, 앞 x, 반폭).
    깊이 오차는 거리² 에 비례해 커진다 → 바닥 허용 높이와 장애물 하한을 거리에 따라 넓힌다
    (10-28: ±2.5cm 고정이면 1.5m 넘는 바닥이 대부분 탈락하고 일부는 장애물 빗살로 찍힘)."""
    r = np.hypot(p[:, 0] - origin[0], p[:, 1] - origin[1])
    tol = Z_FLOOR + CFG["floor_k"] * r ** 2
    far = r < RANGE
    inb = (p[:, 0] > body[0] - 0.05) & (p[:, 0] < body[1] + 0.05) & (np.abs(p[:, 1]) < body[2] + 0.05)
    o = p[far & ~inb & (p[:, 2] > np.maximum(Z_OBS[0], tol + 0.01)) & (p[:, 2] < Z_OBS[1])][:, :2]
    f = p[far & (np.abs(p[:, 2]) < tol)][:, :2]
    return o, f


# ---------- 자기 움직임 ----------
def raster(xy, cell=0.05, n=128):
    img = np.zeros((n, n))
    i = np.floor(xy[:, 0] / cell + n / 2).astype(int)
    j = np.floor(xy[:, 1] / cell + n / 2).astype(int)
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    np.add.at(img, (i[ok], j[ok]), 1.0)
    return np.minimum(img, 3.0)


def phase_shift(a, b):
    """b가 a를 얼마나(칸) 옮긴 것인지 — 위상 상관. 반환 (di, dj, 봉우리 세기)."""
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    r = np.fft.ifft2(B * np.conj(A) / (np.abs(B * np.conj(A)) + 1e-9)).real
    k = np.unravel_index(np.argmax(r), r.shape)
    n = np.array(r.shape)
    d = (np.array(k) + n // 2) % n - n // 2
    return int(d[0]), int(d[1]), float(r[k])


def ego_step(prev_obs, obs, dyaw, cmd_v, cell=0.05, tol=0.15):
    """직전 → 지금 차의 이동 (dx 앞, dy 왼, 출처). 정지물은 차가 dx 가면 −dx만큼 밀려 보인다."""
    if len(prev_obs) > 30 and len(obs) > 30:
        R = np.array([[math.cos(dyaw), -math.sin(dyaw)], [math.sin(dyaw), math.cos(dyaw)]])
        cur = obs @ R.T                                        # 지금 점을 직전 방향 기준으로 (회전 먼저 보정)
        di, dj, peak = phase_shift(raster(prev_obs, cell), raster(cur, cell))
        dx, dy = -di * cell, -dj * cell
        if peak > 0.15 and abs(dx - cmd_v * DT) < tol and abs(dy) < 0.1:
            return dx, dy, "scan"
    return cmd_v * DT, 0.0, "cmd"


# ---------- 등속 예측 (기록만) ----------
def arc(v, w, horizon=2.0, dt=DT):
    x = y = h = 0.0
    out = []
    for _ in range(int(round(horizon / dt))):
        h += w * dt
        x, y = x + v * dt * math.cos(h), y + v * dt * math.sin(h)
        out.append((x, y, h))
    return out


def cv_risks(tracks, cands, body, margin=None):
    """후보 (v, w)마다 0/1 — 움직이는 덩어리(빠르기 0.3m/s 이상·크기 0.8m 이하)를 등속으로 옮겨 2초 안에 차체와 겹치면 1.
    tracks의 점·속도는 지금 차 기준 좌표."""
    margin = CFG.get("cv_margin", 0.1) if margin is None else margin   # 11-02: 0.1이면 차 앞 0.4m를 스쳐 지나가는 사람은 '안 부딪힘'으로 보고 안 줄임 → 0.3
    movers = [t for t in tracks if np.hypot(*t["v"]) > CFG.get("cv_min_speed", 0.3) and np.ptp(t["pts"], 0).max() < 0.8 and t["n"] >= CFG.get("cv_min_n", 3)]
    out = []
    for v, w in cands:
        hit = 0.0
        for k, (x, y, h) in enumerate(arc(v, w)):
            tau = (k + 1) * DT
            c, s = math.cos(h), math.sin(h)
            for t in movers:
                q = t["pts"] + t["v"] * tau - (x, y)
                u, l = c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]
                if ((u > body[0] - margin) & (u < body[1] + margin) & (np.abs(l) < body[2] + margin)).any():
                    hit = 1.0
                    break
            if hit:
                break
        out.append(hit)
    return out


class Tracker:
    """움직이는 덩어리 따라가기 (11-01, 등속 예측용). 2D 지도의 장애물 칸을 덩어리로 묶고, 덩어리 중심을 출발 기준(세계) 좌표로
    옮겨 이전 장면의 덩어리와 잇는다. 속도를 세계 좌표에서 재므로 차가 벽으로 다가가도 벽은 '멈춰 있음'으로 나온다
    (차의 움직임 = 자이로 방향 + 이동 어림을 빼고 잰다). 0.8m보다 큰 덩어리(벽·사물함 줄)는 아예 따라가지 않는다."""

    def __init__(self):
        self.tracks, self.hist = [], []

    @staticmethod
    def blobs(img):
        from scipy import ndimage
        lab, n = ndimage.label(img[..., 1] > 0, structure=np.ones((3, 3)))
        return [CELL_XY[lab == i] for i in range(1, n + 1)]

    def update(self, img, pose, now, rate):
        x, y, h = pose
        c, s = math.cos(h), math.sin(h)
        ob, fr = img[..., 1] > 0, (img[..., 2] > 0) & ~(img[..., 1] > 0)
        def keys(m):                                            # 2D 지도 칸 → 세계 격자 번호 (출발 기준, 0.15m 칸)
            p = CELL_XY[m]
            wi = np.floor((x + c * p[:, 0] - s * p[:, 1]) / CELL).astype(np.int64)
            wj = np.floor((y + s * p[:, 0] + c * p[:, 1]) / CELL).astype(np.int64)
            return wi * 100000 + wj
        ko = keys(ob)
        self.hist.append((now, set(ko.tolist()), set(keys(fr).tolist())))
        self.hist = [q for q in self.hist if now - q[0] <= CFG["cv_bg_s"][1] + 0.05]
        if abs(rate) > CFG["cv_max_rate"]:                     # 빠르게 도는 중: 영상·자이로 시차로 멈춘 물체도 움직여 보인다 → 잇지 않고 버림
            self.tracks = []
            return []
        # 움직이는 칸 = 조금 전(cv_bg_s 범위)에는 바닥으로 보였고 장애물은 없던 자리(주변 1칸 포함)에 지금 장애물이 있는 칸.
        # 벽·사물함은 세계 좌표에서 늘 같은 자리라 '움직임'이 안 된다 — 차가 벽으로 다가가도 마찬가지 (11-01 사용자 지적)
        past = [q for q in self.hist if CFG["cv_bg_s"][0] <= now - q[0] <= CFG["cv_bg_s"][1]]
        dyn = np.zeros_like(ob)
        if past:
            occ = set().union(*[q[1] for q in past])
            free = set().union(*[q[2] for q in past])
            near = {k + di * 100000 + dj for k in occ for di in (-1, 0, 1) for dj in (-1, 0, 1)}
            idx = np.argwhere(ob)
            for (i, j), k in zip(idx, ko.tolist()):
                if k not in near and k in free:
                    dyn[i, j] = True
        dets = []
        for p in self.blobs(np.stack([dyn, dyn, dyn], -1)):
            if np.ptp(p, 0).max() > CFG["cv_max_size"] or np.hypot(*p.mean(0)) > CFG["cv_range"]:
                continue
            dets.append((np.array([x + c * p[:, 0].mean() - s * p[:, 1].mean(), y + s * p[:, 0].mean() + c * p[:, 1].mean()]), p))
        used, out = set(), []
        for tr in self.tracks:                                  # 가까운 순으로 하나씩 잇는다 (0.2초에 0.5m 넘게 못 감)
            t0, c0 = tr["hist"][-1]
            pred = c0 + tr["vw"] * (now - t0)
            best = min((j for j in range(len(dets)) if j not in used), key=lambda j: np.hypot(*(dets[j][0] - pred)), default=None)
            if best is not None and np.hypot(*(dets[best][0] - pred)) < CFG["cv_gate"]:
                used.add(best)
                tr["hist"] = [q for q in tr["hist"] if now - q[0] <= CFG["cv_window"]] + [(now, dets[best][0])]
                tr["pts"], tr["seen"] = dets[best][1], now
            if now - tr["seen"] <= 0.5:
                out.append(tr)
        for j, (cw, p) in enumerate(dets):
            if j not in used:
                out.append({"hist": [(now, cw)], "pts": p, "seen": now, "vw": np.zeros(2)})
        R = np.array([[c, s], [-s, c]])                         # 세계 → 지금 차 기준
        for tr in out:
            ts = np.array([q[0] for q in tr["hist"]])
            if len(ts) >= 3 and ts[-1] - ts[0] >= 0.6:
                cs = np.array([q[1] for q in tr["hist"]])
                tr["vw"] = np.array([np.polyfit(ts - ts[0], cs[:, 0], 1)[0], np.polyfit(ts - ts[0], cs[:, 1], 1)[0]])
            tr["n"], tr["v"] = len(ts), R @ tr["vw"]
            if np.hypot(*tr["vw"]) > CFG["cv_max_speed"]:      # 사람보다 빠르면 잘못 이은 것
                tr["v"] = np.zeros(2)
        self.tracks = out
        return out


# ---------- 빈 방향 고르기 · 장애물 기억 · 회전 제어 (10-29) ----------
# 모델은 차를 길이 1.4m AGV로 상상해 꺾기를 직진보다 위험하게 본다 (10-28 칠판 0.46m 앞: 직진 4% · 왼 6% · 오른 16%)
# → 창고 실험처럼 "방향은 기하 계산, 속도·위험은 Dreamer"로 나눈다 (창고: 경로 A* + 속도 Dreamer).
def wall_ahead(pts, near=0.6, fill=0.8, max_gap=0.15, flat=0.03, heading=None, max_off=20.0):   # 11-01: 벽은 평평도 0.005~0.019, 코앞 사람 0.04~0.07 (run_091 사람을 벽으로 보고 도착) → 0.06 → 0.03
    """앞 near m 안의 평평한 면이 앞 카메라 화각(87°)을 거의 다 채움 = 넓은 벽 (도착).
    10-29: 각도로만 보면 가까운 의자·사람도 '벽'이 되고, 좌우 폭(1.2m)으로 보면 가까운 벽은 화각이 좁아 폭이 안 나온다
    (칠판 0.46m 앞: 보이는 폭 0.78m) → 그 거리에서 보일 수 있는 폭의 80% 이상을 틈(15cm↑) 없이 평평하게 채우면 벽.
    의자는 다리 사이, 사람은 두 다리 사이가 비어 걸러진다."""
    if len(pts) == 0:
        return False
    u = pts[:, 0] - AGV_FRONT
    m = (u > 0.1) & (u < near) & (np.abs(np.degrees(np.arctan2(pts[:, 1], u))) < 40)   # 앞 카메라 시야 안만 (10-31: 옆 카메라 점 35개로
    if m.sum() < 100:                                                       #  '벽'이 돼 1.2m 앞에서 도착 오판)
        return False
    q = pts[m]
    d = float(np.median(q[:, 0])) - AGV_FRONT
    seen = 2 * math.tan(math.radians(43.5)) * max(d, 0.05)                 # 그 거리에서 앞 카메라가 보는 폭
    y = np.sort(q[:, 1])
    span = np.percentile(y, 97) - np.percentile(y, 3)
    a, b = np.polyfit(q[:, 1], q[:, 0], 1)                                  # 면: x = a·y + b
    resid = float(np.std(q[:, 0] - (a * q[:, 1] + b)))
    if heading is not None and abs(math.degrees(heading - math.atan(a))) > max_off:   # 11-02 run_125: 피하다 돌아서 마주친 옆벽을 도착으로 봄
        return False                                                        #  → 출발 방향에 수직인 벽만 (진짜 끝 벽 −3~0°, 옆벽 +37°)
    return bool(span >= fill * min(seen, 2.5) and np.diff(y).max() < max_gap and resid < flat)


def side_wall(pts, side, cap, x0=AGV_FRONT - 0.3, x1=AGV_FRONT + 1.0, min_len=0.6):
    """한쪽(side +1 왼, −1 오른) 벽까지 옆 거리. 가장 가까운 점이 아니라 '앞뒤로 min_len 넘게 이어진 줄'만 벽으로 본다
    (11-01 run_112: 옆에서 따라 걷는 사람 발을 왼쪽 벽으로 보고 오른쪽 사물함에 붙은 채 갔다). 없으면 cap."""
    q = pts[(pts[:, 0] > x0) & (pts[:, 0] < x1) & (side * pts[:, 1] > 0.12)]
    if len(q) < 5:
        return cap
    d = side * q[:, 1]
    for lo in np.arange(0.12, cap, 0.1):                        # 가까운 10cm 띠부터: 그 띠 점들이 앞뒤로 길게 퍼져 있으면 벽
        m = (d >= lo) & (d < lo + 0.15)
        if m.sum() >= 5 and np.ptp(q[m, 0]) >= min_len:
            return float(np.median(d[m]))
    return cap


def turn_free(pts, thetas, half_w, max_d=3.0):
    """제자리에서 θ로 돌아선 뒤 곧게 갈 때 빈 거리. 차는 가운데(기준점)를 축으로 도니, 선을 앞 범퍼가 아니라 가운데에서 긋고
    돌아선 뒤 범퍼가 놓일 거리(AGV_FRONT) 너머의 점만 센다 (11-02 run_147: 범퍼 앞 0.2m 사람 발이 오른쪽 −90° 선 시작을 막아
    '오른쪽 0.3m'로 보고 사물함 쪽 왼쪽으로 돌았다)."""
    out = np.full(len(thetas), max_d)
    for k, th in enumerate(thetas):
        c, s = math.cos(th), math.sin(th)
        u, l = c * pts[:, 0] + s * pts[:, 1], -s * pts[:, 0] + c * pts[:, 1]
        m = (u > AGV_FRONT - 0.05) & (np.abs(l) < half_w)
        if m.any():
            out[k] = min(max_d, max(0.0, float(u[m].min()) - AGV_FRONT))
    return out


def free_dist(pts, thetas, half_w, origin=(AGV_FRONT, 0.0), max_d=3.0):
    """앞 범퍼 가운데에서 방향 θ로 곧게 갈 때, 차 폭 통로(±half_w) 안 가장 가까운 장애물까지 거리 (θ마다)."""
    out = np.full(len(thetas), max_d)
    if len(pts) == 0:
        return out
    d = pts - origin
    for k, th in enumerate(thetas):
        c, s = math.cos(th), math.sin(th)
        u, l = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        m = (u > -0.05) & (np.abs(l) < half_w)
        if m.any():
            out[k] = min(max_d, max(0.0, float(u[m].min())))
    return out


def pick_heading(free, thetas, goal, need, w_goal=None, prev=None, w_prev=0.5, cap=None):
    """충분히 빈(need 이상) 방향 중 '빈 거리 − 목표에서 벗어난 정도 − 직전 방향에서 바뀐 정도'가 큰 것. 없으면 None.
    직전 방향 항: 왼쪽·오른쪽 틈이 비슷할 때 0.2초마다 바뀌어 흔들리지 않게 (10-29 기록 재생: −45° → +45° 뒤집힘)."""
    w_goal = CFG.get("w_goal", 0.4) if w_goal is None else w_goal
    cap = CFG.get("free_cap", 2.0) if cap is None else cap               # 이만큼 비었으면 충분 — 더 먼 쪽을 찾아 옆 의자 틈으로 꺾지 않게
    ok = free >= need
    if not ok.any():
        return None
    score = np.minimum(free, cap) - w_goal * np.abs(thetas - goal)
    if prev is not None:
        score -= w_prev * np.abs(thetas - (prev + 0.0))
    score[~ok] = -1e9
    return float(thetas[int(np.argmax(score))])


class Memory:
    """최근 본 장애물을 차 움직임만큼 옮겨 들고 있는다 — 옆 D455는 0.3m 안을 못 본다(10-28 기록 하위 5% 0.31m)."""

    def __init__(self, keep_s=3.0, cell=0.05):
        self.keep, self.cell, self.pts, self.ts = keep_s, cell, np.zeros((0, 2)), np.zeros(0)

    def update(self, obs, pose, now):
        x, y, h = pose
        c, s = math.cos(h), math.sin(h)
        if len(obs):
            w = np.c_[x + obs[:, 0] * c - obs[:, 1] * s, y + obs[:, 0] * s + obs[:, 1] * c]
            w = np.unique(np.round(w / self.cell), axis=0) * self.cell        # 같은 칸은 하나로
            self.pts, self.ts = np.r_[self.pts, w], np.r_[self.ts, np.full(len(w), now)]
        keep = now - self.ts < self.keep
        self.pts, self.ts = self.pts[keep], self.ts[keep]

    def local(self, pose, near=0.6):
        """지금 차 기준 좌표, 앞 범퍼에서 near m 안 + 앞 카메라가 지금 볼 수 없는 곳(옆 사각)만.
        10-29 실내: 이동을 명령 속도로 어림해 후진·회전 뒤 기억이 어긋나, 앞 카메라로는 2m가 비었는데 기억 속 점이 코앞을 막아
        (기록의 17~23%) 피하기를 끝없이 반복 → 앞 카메라 시야(±40°, 0.16m 밖)는 지금 보이는 것만 믿는다."""
        x, y, h = pose
        c, s = math.cos(h), math.sin(h)
        d = self.pts - (x, y)
        p = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
        u = p[:, 0] - AGV_FRONT
        in_front_view = (u > 0.16) & (np.abs(np.degrees(np.arctan2(p[:, 1], u))) < 40)
        ahead = (u > -0.05) & (np.abs(p[:, 1]) < CFG["car_width"] / 2 + 0.05)   # 바로 앞 통로: 막혀 바퀴가 헛돌면 어림 이동이 앞으로 쌓여
        return p[(np.hypot(u, p[:, 1]) < near) & ~in_front_view & ~ahead]       # 기억 점이 범퍼로 다가온다 → 옆 사각에만 쓴다


class RateCtl:
    """자이로로 좌우 출력 차이(트림, PWM 단위)를 배운다 — 오른쪽 바퀴가 바닥에서 왼쪽의 약 30%밖에 못 냄 (10-31: 모터·바퀴를
    바꿔도 같음, 좌우 같은 출력 1.5초에 오른쪽으로 30~60°). 비율로는 못 맞춰(3배 필요) 출력에 직접 더하고 빼며,
    전진·후진 따로 배우고 주행이 끝나면 trim.json에 남겨 다음 주행이 그 값에서 시작한다.
    부호: 오른쪽 출력(부호 있는 값) + trim, 왼쪽 − trim → trim이 크면 왼쪽(반시계)으로 돈다. 전진·후진 모두 같은 식.
    제자리 회전: 덜 돌면 출력을 조금씩 올린다(boost)."""

    FILE = HERE / "trim.json"

    def __init__(self):
        self.boost, self.slow_n = 0.0, 0
        try:
            self.trim = json.loads(self.FILE.read_text())
        except Exception:                                       # noqa: BLE001
            self.trim = dict(CFG["trim_init"])
        self.w_prev = None

    def step(self, v, w, rate, dt):
        """반환 (w, 제자리 회전 보강, 트림 PWM)."""
        if abs(v) < 0.01 and abs(w) > 0.01:                     # 제자리 회전: 자이로로 회전 속도를 spin_rate 범위에 맞춘다
            lo, hi = CFG["spin_rate"]                           # (카펫은 출력 150에 초당 약 40°, 타일은 같은 출력에 150~260° — 10-31)
            if not getattr(self, "spinning", False):            # 11-02 run_170: 끼어서 못 돌 때 215까지 올린 출력을 다음 회전에 그대로 써
                self.boost, self.slow_n = 0.0, 0                #  풀리는 순간 초당 250°로 200° 돌았다 → 회전마다 처음부터
            self.spinning = True
            self.slow_n = self.slow_n + 1 if abs(rate) < lo else 0
            if self.slow_n >= 2:                                # 출발 직후는 자이로가 늦게 따라온다 — 두 번 연속 느릴 때만 올림
                self.boost = min(CFG["spin_boost_max"], self.boost + 10.0)   # (10-31 타일: 첫 칸에 바로 올렸다가 다음 칸 초당 220°로 넘침) · 상한 낮춤
            elif abs(rate) > hi:                                # 11-01: 2배 넘게 빠르면 한 번에 크게 내린다 (타일에서 3.4~3.8rad/s 넘침)
                self.boost = max(-CFG["spin_pwm"] + 80.0, self.boost - (60.0 if abs(rate) > 2 * hi else 25.0))
            return w, self.boost, 0.0
        self.spinning = False
        if abs(v) < 0.01:
            return 0.0, 0.0, 0.0
        d = "fwd" if v > 0 else "back"
        e = w - rate                                            # +면 더 왼쪽(반시계)으로 돌아야 함 → 트림 증가
        lw = CFG.get("trim_learn_w", 0.1)                        # 11-01 run_096: 0.1이면 '13° 틀어져 −0.25로 되돌리는 중'에는 안 배워 왼쪽으로 계속 흘러 벽에 붙음
        if self.w_prev is not None and abs(w) < lw and abs(self.w_prev) < lw and abs(v) >= CFG["trim_learn_v"]:   # 11-01 run_112: 0.07m/s로 사람 앞에 끼어 못 움직이는 동안 배워 트림 −2.6 → −27.7   # 작은 꺾기 명령일 때만 배움 (10-31 타일: 크게 꺾는 중 배우다 지그재그에 끌려다님)
            self.trim[d] = float(np.clip(self.trim[d] + CFG["trim_ki"] * e * dt, -CFG["trim_max"], CFG["trim_max"]))
        self.w_prev = w
        return w, 0.0, float(np.clip(self.trim[d] + CFG["trim_kp"] * e, -CFG["trim_max"], CFG["trim_max"]))

    def save(self):
        try:
            self.FILE.write_text(json.dumps({k: round(v, 1) for k, v in self.trim.items()}))
        except Exception:                                       # noqa: BLE001
            pass


# ---------- 후보 선택 ----------
def candidates(vmax):
    c = [(v, w) for v in (vmax, vmax / 2) for w in (0.0, 0.4, -0.4, 0.8, -0.8)]
    return c + [(0.0, 0.0)]


def choose(cands, risk, cvr, heading_err, tau, use_cv):
    """위험 기준 미만(use_cv면 등속 예측도 안전) 후보 중 2초 뒤 목표 방향으로 가장 많이 나아가는 것. 없으면 정지."""
    best, score = (0.0, 0.0), -1e9
    for (v, w), r, c in zip(cands, risk, cvr):
        if r >= tau or (use_cv and c > 0) or v == 0:
            continue
        x, y, _ = arc(v, w)[-1]
        g = x * math.cos(heading_err) - y * math.sin(heading_err)     # 목표 방향(지금 기준 −heading_err)으로 간 거리
        sc = g - 0.02 * abs(w)                                         # 같으면 곧게
        if sc > score:
            best, score = (v, w), sc
    return best


# ---------- 모터 표 (모터 특성 측정 주행 → rc/motor_fit.py → car.json "motor_table") ----------
def _interp(x, table):
    xs, ys = np.array(table, float).T
    return float(np.interp(x, xs, ys))


def right_gain(p):
    """왼쪽 출력 p(부호 = 전진/후진)에서 똑바로 가려면 오른쪽에 곱할 비율. 표가 없으면 right_ratio 하나."""
    mt = CFG.get("motor_table") or {}
    key = "fwd" if p >= 0 else "back"
    return _interp(abs(p), mt[key + "_ratio"]) if mt.get(key + "_ratio") else CFG["right_ratio"]


def speed_to_pwm(x):
    """바퀴 속도 x(m/s, 부호 = 방향) → 왼쪽 기준 출력. 표가 있으면 측정한 출력↔속도, 없으면 pwm_min + 비례."""
    if abs(x) < 0.01:
        return 0
    mt = CFG.get("motor_table") or {}
    key = "fwd_speed" if x > 0 else "back_speed"
    if mt.get(key):
        pw, sp = np.array(mt[key], float).T                     # (출력, 속도) 오름차순
        p = float(np.interp(abs(x), sp, pw)) if abs(x) >= sp[0] else pw[0] * abs(x) / max(sp[0], 1e-3) + (1 - abs(x) / max(sp[0], 1e-3)) * CFG["pwm_min"]
    else:
        p = CFG["pwm_min"] + abs(x) * CFG["pwm_per_mps"]
    return int(math.copysign(min(255, p), x))


# ---------- UNO ----------
class Uno:
    def __init__(self, port, on_button, on_key=lambda k: None):
        import serial
        self.s = serial.Serial()
        self.s.port, self.s.baudrate, self.s.timeout = port, 115200, 0.1
        self.s.dtr = False                                    # 열 때 리셋 안 되게 (stty -hupcl과 함께)
        self.s.open()
        self.opened, self.on_button, self.on_key, self.lock = time.time(), on_button, on_key, threading.Lock()
        self.boot = time.time()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            try:
                line = self.s.readline().decode(errors="ignore").strip()
            except Exception:                                   # noqa: BLE001 — USB가 잠깐 끊기면 다시 연다 (10-28: 끊긴 뒤 버튼이 안 먹음)
                time.sleep(1.0)
                try:
                    self.s.close()
                    self.s.open()
                    self.opened = time.time()
                except Exception:                               # noqa: BLE001
                    pass
                continue
            if line == "RC ready":
                if time.time() - self.opened > 3.0:                       # 연 직후 부팅 메시지는 무시
                    self.on_button()
                self.boot = time.time()
            elif line in ("K 0", "K 1") and time.time() - max(self.opened, self.boot) > 3.0:   # 부팅 직후 첫 보고는 무시
                self.on_key(int(line[2]))

    def send(self, line):
        with self.lock:
            try:
                self.s.write((line + "\n").encode())
            except Exception:                                   # noqa: BLE001 — 끊긴 동안 명령은 버린다 (UNO 감시 타이머가 멈춤)
                pass

    def drive(self, v, w, boost=0.0, trim=0.0):
        if abs(v) < 0.01 and abs(w) > 0.01:                     # 제자리 회전: 무거운 차는 작은 출력으로 안 돈다 (10-28: ±110에서 0°)
            s = int(math.copysign(int(np.clip(CFG["spin_pwm"] + boost, 80, 255)), w))
            pwm = [-s, int(np.clip(s * right_gain(s), -255, 255))]
            self.send(f"M {pwm[0] * CFG['left_sign']} {pwm[1] * CFG['right_sign']}")
            return pwm
        L, R = v - w * CFG["track"] / 2, v + w * CFG["track"] / 2
        if v > 0.01:                                            # 앞으로 가는 중엔 한 바퀴도 뒤로 돌리지 않는다 (11-02 점검: 아주 느리게 꺾으면 −89로 역회전)
            L, R = max(L, 0.0), max(R, 0.0)
        now = time.time()
        if v > 0.01 and not getattr(self, "moving", False):    # 11-02: 서 있다 출발할 때 출력 95 안팎이면 '이잉' 소리만 나고 못 감 (정지 마찰)
            self.kick_until = now + CFG["kick_s"]               #  → 처음 kick_s초는 kick_pwm 이상으로 밀어 준다
        self.moving = v > 0.01
        pwm = []
        for x, right in ((L, False), (R, True)):
            p = speed_to_pwm(x)
            q = (p * right_gain(p) + trim) if right else (p - trim)   # 좌우 비율 표 + 자이로로 배운 트림
            if p == 0 or np.sign(q) != np.sign(p):               # 서 있어야 할 바퀴엔 트림도 안 준다 (11-02: 아주 느리게 꺾을 때 0인 바퀴에 트림 5 →
                q = 0                                            #  '최소 110'으로 올리며 다른 바퀴가 193으로 튐) · 트림 때문에 반대로 돌지 않게
            pwm.append(q)
        if v > 0.01 and max(pwm) > 0:                           # 앞으로 갈 때: 빠른 쪽 바퀴가 최소값 이상이 되도록 두 바퀴를 '같은 만큼' 올린다
            need = CFG["kick_pwm"] if now < getattr(self, "kick_until", 0.0) else CFG["pwm_floor"]
            pos = [q for q in pwm if q > 0]
            up = max(0.0, need - min(pos))                      # 11-02: 느린 쪽 바퀴도 최소값 이상 (run_156~159 출발 때 한쪽 88~103 → 그 바퀴만 멈춰 그쪽으로 휨)
            pwm = [q + up if q > 0 else q for q in pwm]          #  두 바퀴를 같은 만큼 올려 차이(꺾기)는 그대로 (run_129: 각각 110으로 맞추면 못 꺾음)
        pwm = [int(np.clip(q, -255, 255)) for q in pwm]
        self.send(f"M {pwm[0] * CFG['left_sign']} {pwm[1] * CFG['right_sign']}")
        return pwm


# ---------- 카메라 ----------
def serials(rs):
    """연결된 카메라 시리얼. 케이블을 꽂고 빼는 순간엔 예외가 난다 (10-28: 시작하다 죽어 버튼이 안 먹음) → 몇 번 다시 읽는다."""
    for _ in range(5):
        try:
            return {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
        except Exception:                                       # noqa: BLE001
            time.sleep(1.0)
    return set()


class Rig:
    """카메라 3대를 콜백으로 받아 최신 깊이만 들고 있는다. 자이로는 D455 하나에서 적분."""

    def __init__(self):
        import pyrealsense2 as rs
        self.rs, self.cams, self.pipes, self.depth = rs, {}, {}, {}
        self.lock = threading.Lock()
        self.yaw, self.gyro_t, self.bias, self.gyro_raw = 0.0, None, 0.0, []
        self.gyro_wall = 0.0                                    # 마지막 자이로 값을 받은 시각 (time.time)
        want = {c["serial"] for c in CFG["cams"]}
        for _ in range(12):                                   # 부팅 직후엔 카메라가 늦게 잡힌다 — 최대 60초 기다림
            have = serials(rs)
            if want <= have:
                break
            time.sleep(5)
        missing = want - have
        if missing:
            print("경고: 카메라 없음", sorted(missing), "— 있는 카메라로만 실행", flush=True)
        self.gyro = CFG["gyro_serial"] if CFG["gyro_serial"] not in missing else next(   # 없으면 다른 옆 D455 (둘 다 같은 방향으로 뒤집혀 세로축이 같다)
            (x["serial"] for x in CFG["cams"] if x.get("upside_down") and x["serial"] not in missing), None)
        for c in CFG["cams"]:
            if c["serial"] not in missing:
                for attempt in range(2):
                    try:
                        self.start(c)
                        break
                    except Exception as e:                      # noqa: BLE001 — 한 대가 안 켜져도 프로그램은 살아 있어야 버튼을 받는다
                        print("카메라 켜기 실패", c["role"], e, flush=True)
                        if attempt == 0:                        # 10-31: 오른쪽 D455가 부팅 때마다 I/O 오류 → 장치 리셋 후 한 번 더
                            self.reset_device(c["serial"])
        self.load_calib()

    def start(self, c):
        rs = self.rs
        cam = Cam(c)
        cfg = rs.config()
        cfg.enable_device(c["serial"])
        cfg.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 15)
        if self.gyro is None and (c["serial"] == CFG["gyro_serial"] or c.get("upside_down")):
            self.gyro = c["serial"]                             # 11-01: 켤 때 카메라가 다 빠져 있다가 나중에 붙으면 자이로를 아무도 안 켰다 (run_084~087 자이로 0)
        if c["serial"] == self.gyro:
            cfg.enable_stream(rs.stream.gyro)
        pipe = rs.pipeline()
        prof = pipe.start(cfg, lambda f, cam=cam: self._cb(cam, f))
        intr = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        ds = prof.get_device().first_depth_sensor()
        cam.scale = ds.get_depth_scale()
        if CFG.get("laser_power") and ds.supports(rs.option.laser_power):     # 11-03 저녁 사용자: 레이저 세게 (기본 150mW) — 반짝이는 바닥 빈 픽셀 줄이기
            ds.set_option(rs.option.laser_power, float(min(CFG["laser_power"], ds.get_option_range(rs.option.laser_power).max)))
            print("레이저", c["role"], f"{ds.get_option(rs.option.laser_power):.0f}mW", flush=True)
        cam.set_intrinsics(intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy, CFG["pixel_step"])
        self.cams[cam.role], self.pipes[cam.role] = cam, pipe

    def stale(self, max_age=0.5):
        """영상이 max_age초 넘게 안 들어온 카메라 (10-28: 다시 꽂은 앞 카메라가 첫 장면에서 멈춰 앞을 못 본 채 달림)."""
        now = time.time()
        with self.lock:
            return [r for r in self.cams if r not in self.depth or now - self.depth[r][0] > max_age]

    def restart(self, role):
        """멈춘 카메라 다시 켜기."""
        c = next(x for x in CFG["cams"] if x["role"] == role)
        try:
            self.pipes[role].stop()
        except Exception:                                       # noqa: BLE001
            pass
        with self.lock:
            self.depth.pop(role, None)
        for attempt in range(2):                                # 11-01: 오른쪽 D455가 주행 중 멈춘 뒤 다시 켜기에서 I/O 오류 → 리셋하고 한 번 더
            try:
                self.start(c)
                print("카메라 다시 켬", role, flush=True)
                return
            except Exception as e:                              # noqa: BLE001
                print("카메라 다시 켜기 실패", role, e, flush=True)
                if attempt == 0:
                    self.reset_device(c["serial"])

    def reset_device(self, serial):
        try:
            for d in self.rs.context().query_devices():
                if d.get_info(self.rs.camera_info.serial_number) == serial:
                    d.hardware_reset()
                    print("카메라 리셋", serial, flush=True)
            time.sleep(6.0)
        except Exception as e:                                  # noqa: BLE001
            print("카메라 리셋 실패", serial, e, flush=True)

    def add_missing(self):
        """나중에 꽂은 카메라를 붙인다 (버튼을 누를 때마다 확인)."""
        have = serials(self.rs)
        for c in CFG["cams"]:
            if c["role"] not in self.cams and c["serial"] in have:
                try:
                    self.start(c)
                    print("카메라 추가", c["role"], c["serial"], flush=True)
                except Exception as e:                          # noqa: BLE001
                    print("카메라 추가 실패", c["role"], e, flush=True)
        self.load_calib()
        time.sleep(1.0)

    def _cb(self, cam, f):
        rs = self.rs
        if f.is_frameset():
            d = f.as_frameset().get_depth_frame()
            if d:
                with self.lock:
                    self.depth[cam.role] = (time.time(), np.asanyarray(d.get_data()).astype(np.float32) * cam.scale)
        elif f.is_motion_frame() and f.get_profile().stream_type() == rs.stream.gyro:
            g = f.as_motion_frame().get_motion_data()
            t = f.get_timestamp() / 1000.0
            rate = CFG["gyro_sign"] * getattr(g, CFG["gyro_axis"])
            with self.lock:
                self.gyro_raw.append(rate)
                if len(self.gyro_raw) > 400:
                    self.gyro_raw = self.gyro_raw[-400:]
                if self.gyro_t is not None:
                    self.yaw += (rate - self.bias) * (t - self.gyro_t)
                self.gyro_t = t
                self.gyro_wall = time.time()

    def latest(self):
        with self.lock:
            return dict(self.depth), self.yaw

    def calibrate(self, path=None):
        """정지 1초: 카메라마다 바닥면 → 기울기·높이, 자이로 영점."""
        time.sleep(1.0)
        dep, _ = self.latest()
        out = {}
        for role, cam in self.cams.items():
            if role not in dep:
                continue
            r = fit_floor(cam.body_points(dep[role][1]))
            if r:
                cam.R_tilt, cam.t[2] = r[0], r[1]
                out[role] = {"R": r[0].tolist(), "h": r[1]}
        with self.lock:
            if self.gyro_raw:
                self.bias = float(np.mean(self.gyro_raw[-200:]))
        out["gyro_bias"] = self.bias
        if path:
            (path / "calib.json").write_text(json.dumps(out, indent=1))
        (HERE / "calib_last.json").write_text(json.dumps(out, indent=1))
        return out

    def load_calib(self):
        f = HERE / "calib_last.json"
        if f.exists():
            c = json.loads(f.read_text())
            for role, cam in self.cams.items():
                if role in c:
                    cam.R_tilt, cam.t[2] = np.array(c[role]["R"]), c[role]["h"]

    def sense(self, dep, body):
        """깊이 → (장애물 xy, 바닥 xy, 2D 지도). 카메라마다 자기 위치 기준으로 거리 허용치를 주고 시선 사이 빈 공간을 채운다."""
        views = []
        for r, (_, d) in dep.items():
            cam = self.cams[r]
            o, f = split(cam.car_points(d), body, origin=cam.t[:2])
            views.append((cam.t[:2], o, f))
        obs = np.concatenate([v[1] for v in views]) if views else np.zeros((0, 2))
        floor = np.concatenate([v[2] for v in views]) if views else np.zeros((0, 2))
        return obs, floor, bev(obs, floor, free_space(views) if CFG["free_fill"] else None)

    def points(self, dep):
        ps = [self.cams[r].car_points(d) for r, (_, d) in dep.items()]
        return np.concatenate(ps) if ps else np.zeros((0, 3))


# ---------- 주행 ----------
def read_ctrl():
    """판단 방식: mode_ctrl 파일(wm·rule·collect) — 예전 mode_rule 파일도 인정."""
    f = HERE / "mode_ctrl"
    if f.exists() and f.read_text().strip() in ("wm", "wm_only", "rule", "collect"):
        return f.read_text().strip()
    return "rule" if (HERE / "mode_rule").exists() else "wm"          # 11-03 저녁 사용자: 기본은 월드모델 + 등속 예측 (가로지르는 사람은 등속, 나머지는 드리머)


def new_run_dir(prefix=""):
    """기록 폴더 이름: 번호 + 시각. Xavier 시계가 켤 때마다 1999-12-31로 돌아가 시각만으로는 순서가 섞인다."""
    root = Path(CFG["runs"]).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    n = 1 + max([int(m.group(1)) for p in root.iterdir() for m in [re.search(r"run_(\d{3})_", p.name)] if m] + [0])
    d = root / f"{prefix}run_{n:03d}_{time.strftime('%H%M%S')}"
    d.mkdir()
    return d


def body_box():
    """RC카 실제 차체 (기준점 좌표): 뒤 x, 앞 x, 반폭."""
    return (AGV_FRONT - CFG["car_length"], AGV_FRONT, CFG["car_width"] / 2)


class Car:
    def __init__(self):
        self.run, self.cal_req, self.presses = False, False, []
        self.rig = Rig()
        self.uno = Uno(CFG["port"], self._button, self._key)
        import wm_bev
        wm_bev.H = CFG.get("horizon", 10)                               # 11-03: 상상 길이 15칸(3초) — 0.2m/s에선 2초가 0.4m뿐이라 옆에서 오는 사람을 '안 부딪힘'으로 봄
        self.wm = wm_bev.Lookahead(Path(CFG["ckpt"]).expanduser(), samples=CFG["samples"])
        import nav
        self.nav = nav
        self.wm.reset()                                           # 첫 계산은 GPU 준비로 30초 넘게 걸린다 (10-28 실측 32초) — 미리 해 둔다
        img0 = np.zeros((N, N, 3), np.uint8)
        for _ in range(2):
            self.wm.observe(img0, (0.0, 0.0))
            self.wm.risks(candidates(CFG["vmax"]))
        print("준비 완료 — UNO 리셋 버튼으로 주행 시작", flush=True)

    def _button(self):
        if self.run:
            self.run = False                                    # 달리는 중이면 바로 정지
        else:
            self.presses.append(time.time())
            print(f"버튼 {len(self.presses)}번째", flush=True)

    def _key(self, k):
        if not self.run:
            self.cal_req = True

    def loop(self):
        while True:
            if self.presses and time.time() - self.presses[-1] > CFG["double_press_s"]:   # 더 누르는지 기다렸다가 횟수로 고름
                n, self.presses = len(self.presses), []
                if (HERE / "next_motor").exists():                     # AGX에서 next_motor 파일을 걸어 두면 버튼 한 번으로 모터 측정
                    (HERE / "next_motor").unlink()
                    self.cal_req = True
                elif n >= 2:                                           # 두 번 = 판단 방식 전환 (비교 시연): 바퀴 1번 흔듦 = 월드모델, 2번 = 거리 규칙
                    order = ["wm", "wm_only", "rule", "collect"]       # 11-03 저녁: 버튼 두 번마다 월드모델+등속(기본) → 월드모델만 → 거리 규칙 → 데이터 수집
                    nxt = order[(order.index(read_ctrl()) + 1) % len(order)]
                    (HERE / "mode_rule").unlink(missing_ok=True)
                    (HERE / "mode_ctrl").write_text(nxt)
                    print("판단 방식:", {"wm": "월드모델 + 등속 예측", "wm_only": "월드모델만 (등속 예측 끔)", "rule": "거리 규칙",
                                       "collect": "데이터 수집 (판단 끔 · 0.35m 안전정지만)"}[nxt], flush=True)
                    self.wiggle(order.index(nxt) + 1)
                else:
                    self.run = True
                    self.safe(self.drive_once)
            if self.cal_req:
                self.cal_req = False
                self.run = True
                self.safe(self.calib_drive)
            time.sleep(0.05)

    def safe(self, fn):
        try:
            fn()
        except Exception:                                       # noqa: BLE001 — 죽지 말고 멈춘 뒤 다음 버튼을 기다린다
            import traceback
            traceback.print_exc()
            self.uno.send("S")
            self.run = False
            self.wiggle()

    def wiggle(self, n=2):
        """신호: 바퀴를 좌우로 n번 짧게 흔든다 (화면 없이도 알 수 있게). 출발 못 함 = 2번."""
        for _ in range(n):
            for a in (130, -130):
                t0 = time.time()
                while time.time() - t0 < 0.25:
                    self.uno.send(f"M {a} {-a}")
                    time.sleep(0.05)
        self.uno.send("S")

    def cams_ok(self):
        """출발 전: 앞 카메라가 있고 영상이 계속 들어오는지. 멈췄으면 한 번 다시 켜 보고, 그래도 안 되면 출발하지 않는다."""
        for r in self.rig.stale():
            self.rig.restart(r)
        time.sleep(1.5)
        bad = self.rig.stale()
        missing = [c["role"] for c in CFG["cams"] if c["role"] not in self.rig.cams]
        if missing or bad:                                         # 11-02 사용자: 카메라 하나라도 안 들어오면 출발 금지 (run_168: 왼쪽 없이 달림)
            print("카메라가 다 안 들어와 출발하지 않음 — 없음", missing, "· 영상 멈춤", bad, "→ USB 다시 꽂고 버튼", flush=True)
            self.run = False
            self.wiggle()
            return False
        if time.time() - self.rig.gyro_wall > 1.0:                 # 11-01: 자이로 없이 달리면 방향을 몰라 빙빙 돈다
            print("자이로 값이 없어 출발하지 않음 — 옆 카메라(D455) USB 다시 꽂고 버튼", flush=True)
            self.run = False
            self.wiggle()
            return False
        if bad:
            print("경고: 영상 멈춘 카메라", bad, flush=True)
        return True

    def calib_drive(self):
        """모터 특성 측정 (버튼 두 번): 좌우 같은 출력으로 전진·후진을 번갈아(제자리 근처 유지), 이어서 제자리 회전 좌·우.
        구간마다 자이로 회전 속도(좌우 어긋남)와 앞 카메라 벽 거리(실제 속도)를 0.1초마다 기록 → rc/motor_fit.py로 표를 만든다.
        벽을 정면으로 1.5m 앞, 뒤로 1m 비워 둔다. 앞 0.3m 안·들어 올림·앞 카메라 멈춤·버튼이면 바로 멈춘다."""
        if len(self.rig.cams) < len(CFG["cams"]):
            th = threading.Thread(target=self.rig.add_missing, daemon=True)
            th.start()
            th.join(10.0)
        if not self.cams_ok():
            return
        run_dir = new_run_dir("cal_")
        self.uno.send("S")
        self.rig.calibrate(run_dir)
        mc, body = CFG["motor_cal"], body_box()
        # 전진끼리·후진끼리 묶는다: 전진↔후진을 바꿀 때마다 바퀴형 캐스터가 뒤집히며 차가 크게 틀어져(10-31 측정: 한 번에 최대 100°)
        # 좌우 비교가 안 된다. 벽 3m 앞·뒤 1.5m 비우기.
        # 검증(vfwd·vback): 지금 표로 '직진하라' 했을 때 남는 휨 → 0이 될 때까지 측정·적용을 되풀이한다 (rc/motor_fit.py)
        # 회전 확인은 뒤로: 먼저 돌면 벽을 안 보게 돼 이후 속도를 못 잰다
        segs = ([("fwd", P) for P in mc["levels"][:3]] + [("vfwd", 150)]
                + [("back", P) for P in mc["levels"][:3]] + [("vback", 150)]
                + [("rturn", 200), ("lturn", 200)] + [(k, P) for P in mc["spins"] for k in ("ccw", "cw")])
        rows, why, t0 = [], "끝", time.time()
        for si, (kind, P) in enumerate(segs):
            cmd = {"fwd": (P, P), "back": (-P, -P), "ccw": (-P, P), "cw": (P, -P), "rturn": (P, P // 2), "lturn": (P // 2, P),
                   "vfwd": None, "vback": None}[kind]
            seg0 = time.time()
            while time.time() - seg0 < mc["seg_s"] * (2 if cmd is None else 1):
                if not self.run:
                    why = "버튼"
                    break
                if cmd is None:                                  # 검증: 주행 때와 같은 변환(표)으로 0.15m/s 직진, 자이로 보정은 끔
                    self.uno.drive(mc["verify_v"] * (1 if kind == "vfwd" else -1), 0.0)
                else:
                    self.uno.send(f"M {cmd[0] * CFG['left_sign']} {cmd[1] * CFG['right_sign']}")
                dep, yaw = self.rig.latest()
                obs, floor, _ = self.rig.sense(dep, body)
                fmin = float(free_dist(obs, [0.0], body[2] + 0.05)[0])
                fd = dep.get("front")
                c = fd[1][100:140, 192:232] if fd is not None else np.zeros(1)
                center = float(np.median(c[c > 0])) if (c > 0).any() else 0.0
                rows.append((time.time() - t0, si, P, yaw, center, fmin, len(floor)))
                if (kind in ("fwd", "vfwd", "rturn", "lturn") and fmin < 0.3) or len(floor) < CFG["min_floor_pts"] or "front" in self.rig.stale():
                    why = "앞 장애물" if fmin < 0.3 else ("들어 올림" if len(floor) < CFG["min_floor_pts"] else "앞 카메라 멈춤")
                    break
                time.sleep(0.1)
            self.uno.send("S")
            if why != "끝":
                break
            time.sleep(mc["gap_s"])
        self.uno.send("S")
        self.run = False
        np.savez(run_dir / "motor.npz", rows=np.array(rows, float), segs=np.array([f"{k}:{P}" for k, P in segs]),
                 cols=np.array(["t", "seg", "pwm", "yaw", "front_center", "fmin", "nfloor"]))
        print("모터 측정", why, run_dir, f"{len(rows)}칸", flush=True)

    def drive_once(self):
        """방향은 빈 방향 고르기(기하), 속도·정지는 Dreamer 위험, 오래 막히면 가장 넓은 빈 쪽으로 자이로 보며 돌기."""
        if len(self.rig.cams) < len(CFG["cams"]):                 # 빠진 카메라가 나중에 꽂혔으면 붙인다 (멈춰 버려도 10초 뒤 포기)
            th = threading.Thread(target=self.rig.add_missing, daemon=True)
            th.start()
            th.join(10.0)
        if not self.cams_ok():
            return
        run_dir = new_run_dir()
        self.uno.send("S")
        cal = self.rig.calibrate(run_dir)
        ctrl = read_ctrl()
        (run_dir / "ctrl.txt").write_text(ctrl)
        print("주행 시작", run_dir, "판단", "거리 규칙" if ctrl == "rule" else "월드모델", "바닥 보정",
              {k: round(v["h"], 3) for k, v in cal.items() if isinstance(v, dict)}, flush=True)
        self.wm.reset()
        body = body_box()
        half = body[2] + CFG["side_margin"]
        thetas, wide = np.radians(np.arange(-60, 61, 5)), np.radians(np.arange(-120, 121, 5))
        mem, rc = Memory(CFG["mem_s"]), RateCtl()
        x = y = 0.0
        _, yaw0 = self.rig.latest()
        prev_yaw, t_prev, act, rec, chunk = yaw0, time.time(), (0.0, 0.0), [], 0
        wait_s, esc, t_start, last_restart, th_prev, commit, near_s = 0.0, None, time.time(), 0.0, None, None, 0.0
        goal_base, last_esc = 0.0, None                                 # 진행 방향 (출발 기준) · 직전 피하기 (방향, 시각)
        bypass_until, block_s, center = 0.0, 0.0, 0.0
        wall_mem = [(9.0, -9.0), (9.0, -9.0)]                           # 왼·오른 벽 (거리, 본 시각)                                # 차선 모드에서 오래 막히면 이 시각까지 넓게 비켜 간다 · 막혀 못 나아간 시간
        self.trk, self.cv_last = Tracker(), (-9.0, [0.0] * 3)           # 등속 예측용 움직이는 덩어리 (주행마다 새로)
        last_mode, last_switch = "go", 0.0
        prev_raw = [False] * 3                                          # 직전 칸에 후보별 위험이 기준을 넘었나
        next_t = time.time()
        while self.run and (CFG["max_run_s"] <= 0 or time.time() - t_start < CFG["max_run_s"]):   # 11-02: 0 = 시간 제한 없음 (버튼으로 끔)
            next_t = max(next_t + DT, time.time())                     # 늦어지면 따라잡지 말고 지금부터 0.2초 간격
            dep, yaw = self.rig.latest()
            now = time.time()
            dt = max(1e-3, now - t_prev)
            rate = (yaw - prev_yaw) / dt                               # 자이로로 잰 실제 회전 속도
            h_prev, heading = prev_yaw - yaw0, yaw - yaw0
            x += act[0] * CFG["odo_scale"] * dt * math.cos(h_prev)     # 이동은 명령 속도로 어림 (몇 초 기억용이라 충분)
            y += act[0] * CFG["odo_scale"] * dt * math.sin(h_prev)
            prev_yaw, t_prev = yaw, now
            obs, floor, img = self.rig.sense(dep, body)
            self.side_blind = {sd: (role in dep and float(np.mean(dep[role][1] > 0)) < CFG["blind_valid"])   # 11-02 run_146·147: 사람이 오른쪽 카메라
                               for sd, role in ((1, "left"), (-1, "right"))}                                    #  코앞(0.3m 안)에 서면 화면이 까매져 '빈 곳'처럼 보임
            mem.update(obs, (x, y, heading), now)
            pts = np.r_[obs, mem.local((x, y, heading))] if len(mem.pts) else obs
            free = free_dist(pts, thetas, half)
            fmin = float(free_dist(pts, [0.0], body[2] + 0.05)[0])
            goal_h = goal_base                                         # 목표 방향 (출발 기준)
            if commit is not None:                                     # 피한 직후: 피한 방향을 목표로 유지하다 commit_s에 걸쳐 원래 방향으로
                f = min(1.0, (now - commit[1]) / CFG["commit_s"])          # (10-31 사람 장면: 피하자마자 사람 쪽으로 되돌아가 3번 다시 막힘)
                goal_h = goal_base + (commit[0] - goal_base) * (1 - f)
                if f >= 1.0:
                    commit = None
            goal = float(np.clip(math.atan2(math.sin(goal_h - heading), math.cos(goal_h - heading)), thetas[0], thetas[-1]))
            lane = CFG.get("lane_deg")                                 # 11-01 차선 모드: 출발 방향 ±lane° 안에서만 (옆으로 비켜 가지 않음 · 피하기 없음)
            bypass = lane is not None and now < bypass_until           # 11-01 사용자 제안: 5초 넘게 막혀 있으면 장애물로 보고 옆으로 돌아간다 (창고 실험의 '막히면 다시 경로')
            if bypass:                                                 #  → 잠시 ±bypass_deg로 넓혀 빈 쪽으로, 끝나면 ±lane으로 돌아와 원래 방향으로
                lane = CFG["bypass_deg"]
            if lane is not None and not bypass and CFG.get("center_k") and len(pts):   # 11-01: 통로 가운데로 — 벽에 붙으면 벽을 장애물로 보고 느려짐
                dl, dr = side_wall(pts, 1, CFG["center_cap"]), side_wall(pts, -1, CFG["center_cap"])
                for i, d in ((0, dl), (1, dr)):                        # 11-02 run_119: 벽이 0.38m ↔ '없음'으로 깜빡여 평균 4°밖에 안 틀었다 → 본 벽은 1초 기억
                    if d < CFG["center_cap"]:
                        wall_mem[i] = (d, now)
                dl = wall_mem[0][0] if now - wall_mem[0][1] < CFG["wall_hold_s"] else dl
                dr = wall_mem[1][0] if now - wall_mem[1][1] < CFG["wall_hold_s"] else dr
                want = float(np.clip(CFG["center_k"] * (dl - dr), -math.radians(CFG["center_max"]), math.radians(CFG["center_max"])))
                center = 0.7 * center + 0.3 * want                     #  0.2초마다 출렁이지 않게 부드럽게
                goal = float(np.clip(goal + center, thetas[0], thetas[-1]))
            if lane is not None:                                       #  → 남는 판단은 드리머의 갈지·줄일지·설지 (창고 실험의 '경로 따라가며 속도만'과 같은 구조)
                free = np.where(np.abs(thetas - goal) <= math.radians(lane), free, 0.0)
            self.wm.observe(img, act)
            tracks = self.trk.update(img, (x, y, heading), now, rate)
            cvr = [0.0, 0.0, 0.0]
            cands, risk, th = [(0.0, 0.0)], [0.0], None
            if esc is None and not bypass and abs(heading - goal_base) < math.radians(30) and wall_ahead(pts, CFG["arrive_dist"], heading=heading - goal_base):
                self.uno.send("S")                                     # 출발 방향의 넓은 벽 = 도착
                print("도착 (앞 벽)", flush=True)
                rec.append({"t": now, "bev": img, "imag": np.zeros((2, N, N, 3), np.uint8), "pose": (x, y, heading), "cmd": (0.0, 0.0), "pwm": [0, 0], "rate": rate,
                            "w_send": 0.0, "risk": [0.0] * 3, "cand": [(0.0, 0.0)] * 3, "mode": "arrived", "fmin": fmin, "cv": [0.0] * 3,
                            "theta": np.nan, "free": free, "nfloor": len(floor), "nmem": len(mem.pts),
                            "depth": {r: (d[0], (d[1][::2, ::2] * 1000).astype(np.uint16)) for r, d in dep.items()}})
                break
            if esc is None:
                prev = None if th_prev is None else math.atan2(math.sin(th_prev - heading), math.cos(th_prev - heading))
                th = pick_heading(free, thetas, goal, CFG["need_free"], prev=prev)
                if th is None and lane is not None:
                    th = float(thetas[int(np.argmin(np.abs(thetas - goal)))])   # 차선이 막혀도 돌지 않고 차선 방향으로 — 속도는 드리머·안전장치가 0으로
                if th is None:
                    esc, why = self.escape(pts, wide, heading, now, half, goal_base), "막힘"
            if esc is None:
                k = int(np.argmin(np.abs(thetas - th)))
                aim = goal if (lane is not None and abs(th - goal) <= math.radians(5)) else th   # 차선: 5° 칸이 아닌 실제 방향 오차로 (11-01: 5° 칸 → 명령 0.04rad/s로 못 버팀)
                w_des = float(np.clip((CFG["lane_k"] if lane is not None else CFG["steer_k"]) * aim - CFG["steer_damp"] * rate, -CFG["w_max"], CFG["w_max"]))
                #  ↑ 11-02: 이미 그쪽으로 빠르게 돌고 있으면 덜 꺾는다(감쇠). 기록으로 맞춘 회전 모형 모의실험: 감쇠 없이 kp25·1.2는 지연이 조금만 늘어도 ±42° 흔들림(run_164와 같음)
                w_des = float(np.clip(w_des, act[1] - CFG["dw_max"], act[1] + CFG["dw_max"]))   # 0.2초마다 급하게 안 바뀌게 (타일에서 ±2.5rad/s 출렁임)
                v_des = CFG["vmax"] * (float(np.clip((free[k] - CFG["stop_dist"]) / 0.8, 0.35, 1.0)) if CFG.get("geo_slow", True) else 1.0)
                #  ↑ 빈 거리가 짧으면 천천히 (11-03: geo_slow 끔 — 속도는 월드모델만 정한다, 사용자 원칙)
                cands = [(v_des, w_des), (v_des / 2, w_des), (0.0, 0.0)]
                risk = [r for r, _ in self.wm.risks(cands)]
                if CFG["use_cv"] and ctrl in ("wm", "collect"):        # 11-01: 시뮬레이터 최종 시스템과 같게 — 드리머와 등속 예측이 둘 다 안전해야 그 속도로 (수집 때는 계산·기록만)
                    cvr = cv_risks(tracks, cands, body)
                    if cvr[0]:
                        self.cv_last = (now, cvr)
                    elif now - self.cv_last[0] < CFG["cv_hold_s"]:     # 한 번 잡히면 1초는 조심 (움직이는 사람은 0.2초마다 잡혔다 놓쳤다 함)
                        cvr = list(self.cv_last[1])
                    if cvr[0] and risk[0] < CFG["tau"]:
                        print(f"등속 예측: 움직이는 물체가 2초 안에 길과 겹침 → {'반 속도' if not cvr[1] else '정지'}", flush=True)
                raw = [r >= CFG["tau"] for r in risk]
                hot = [a and (b or r >= CFG["tau_urgent"]) for a, b, r in zip(raw, prev_raw, risk)]
                prev_raw = raw                                           # 11-03 run_190: 빈 곳에서 위험이 한 칸만 7%를 넘어도 서서 움찔움찔
                #  → 두 칸(0.4초) 연속 넘거나 15% 넘을 때만 위험으로 본다 (오늘 기록: 빈 곳 정지 7→1번, 사람 앞 정지는 0.2초 늦어짐)
                if not hot[0] and not cvr[0]:
                    (v, w), mode = cands[0], "go"
                elif not hot[1] and not cvr[1]:
                    (v, w), mode = cands[1], "slow"
                else:
                    v, w, mode = 0.0, 0.0, "wait"                         # Dreamer가 위험하다고 봄 (예: 다가오는 사람)
                if last_mode == "wait" and mode != "wait" and fmin < CFG["bypass_near"] and lane is not None and not bypass:
                    v, w, mode = 0.0, 0.0, "wait"                         # 11-03 run_185: 드리머가 세운 뒤 위험이 6.9%로 잠깐 내려가 0.28m 앞 사람에게 다시 출발해 부딪힘
                    #  → 한 번 세웠으면 앞 bypass_near 안이 빌 때(비켜 줌)까지 계속 기다린다. 2초 넘으면 아래에서 돌아가기
                if ctrl == "collect":                                    # 11-02 데이터 수집: 드리머·등속 예측은 계산·기록만, 0.35m 안전정지까지 그대로 간다
                    (v, w), mode = cands[0], "go"                        #  → '그대로 갔으면 부딪혔을 순간'이 생겨 드리머 실제 데이터 학습에 쓸 정답이 된다
                if ctrl == "rule":                                       # 비교용 거리 규칙 (초음파처럼): 고른 방향 앞이 가까우면 감속·정지, 위험값은 기록만
                    if free[k] < CFG["rule_stop"]:
                        v, w, mode = 0.0, 0.0, "wait"
                    elif free[k] < CFG["rule_slow"]:
                        (v, w), mode = cands[1], "slow"
                    else:
                        (v, w), mode = cands[0], "go"
                # 위험이 기준 근처에서 오르내리면 0.2초마다 섰다 갔다 하며 거의 못 간다 (10-29 의자 장면 12초에 정지·출발 20번)
                # → 바꾼 결정은 최소 hold_s 유지. 단 아주 위험하면(urgent) 바로 정지
                if mode != last_mode and now - last_switch < CFG["hold_s"] and not (mode == "wait" and (min(risk[:2]) > CFG["tau_urgent"] or (cvr[0] and cvr[1]))):
                    mode = last_mode
                    v, w = (0.0, 0.0) if mode == "wait" else (cands[0] if mode == "go" else cands[1])
                if mode != last_mode:
                    last_mode, last_switch = mode, now
                moving_only = bool(cvr[0]) and risk[0] < CFG["tau"]   # 11-02 점검: 지나가는 사람(등속 예측) 때문에 기다린 건 '막힘'으로 안 센다 → 2초 비켜 가기가 괜히 돌지 않게
                wait_s = wait_s + dt if (mode == "wait" and not moving_only and fmin < CFG["bypass_near"]) else 0.0   # 11-03: 앞 1m 안에 실제로 무언가 있을 때만 '막힘' (빈 곳에서 드리머가 괜히 서도 비켜 가지 않게)
                if wait_s > CFG["wait_escape_s"] and free[k] >= CFG["pass_free"]:   # 11-01: 앞이 비었는데 기다림(꺾는 후보를 위험하게 보는 버릇) → 반 속도로 지나감
                    (v, w), mode = cands[1], "creep"                     #  (기다림의 95~100%가 앞 1m 넘게 빈 때 · 3초 뒤 90° 피하기가 복도에서 빙빙 돌게 했다)
                elif wait_s > CFG["wait_escape_s"] and lane is None:                      # 정말 막혀 있으면 (서 있는 사람 등) 돌아서 피한다
                    esc, why, wait_s = self.escape(pts, wide, heading, now, half, goal_base), "대기", 0.0
            if esc is not None and now >= esc["back_until"] and esc.get("pick_after_back"):   # 11-02 run_137: 코앞(0.2m)에서 고른 방향은 다리에 가려 엉뚱 → 뒤로 뺀 뒤 다시 본다
                e2 = self.escape(pts, wide, heading, now, half, goal_base, allow_back=False)
                esc.update(target=e2["target"], until=e2["until"], pick_after_back=False)
                esc.pop("dir", None)
            if esc is not None:
                err = math.atan2(math.sin(esc["target"] - heading), math.cos(esc["target"] - heading))
                esc.setdefault("dir", 1.0 if err >= 0 else -1.0)    # 처음 정한 쪽으로만 돈다 (10-31 타일: 넘어가면 반대로 돌기를 반복)
                if now < esc["back_until"]:
                    v, w, mode = -CFG["escape_back_v"], 0.0, "back"
                elif err * esc["dir"] > max(math.radians(15), abs(rate) * CFG["spin_lead_s"]) and now < esc["until"]:   # 관성만큼 미리 멈춤 (11-01: 멈춘 뒤 최대 45° 더 돎)
                    v, w, mode = 0.0, 0.8 * esc["dir"], "turn"
                else:
                    commit = (esc["target"] - 0.0, now)                 # 피한 방향(출발 기준)을 잠시 목표로
                    side = esc["target"] - goal_base
                    if last_esc is not None and now - last_esc[1] < CFG["flip_s"] and side * (last_esc[0] - goal_base) < 0:
                        goal_base = esc["target"]                       # 11-01 구석(run_077): 좌·우 피하기를 번갈아 6번 → 진행 방향을 피한 쪽으로 바꾼다
                        print(f"새 진행 방향 {math.degrees(goal_base):+.0f}° (막힌 쪽 포기)", flush=True)
                    last_esc = (esc["target"], now)
                    esc = None
                    v, w, mode = 0.0, 0.0, "turned"
            if mode in ("go", "slow", "creep") and fmin < CFG["stop_dist"]:   # 최후 안전장치 (11-02 run_136: |꺾기|≥0.3이면 건너뛰어 0.12m 사람에게 계속 밀고 감 → 조건 뺌)
                # 고른 방향이 옆이면 제자리에서 그쪽으로 돌아선다 (10-31 의자: 오른쪽 20°를 골랐지만 회전이 작아 16초 정지)
                v, w, mode = (0.0, math.copysign(0.8, th), "stop_turn") if (th is not None and abs(th) >= math.radians(10) and (lane is None or bypass)) else (0.0, 0.0, "stop_near")
                near_s += dt                                            # 앞에 막혀 서 있는 시간도 센다 → 3초면 피하기
                if near_s > CFG["wait_escape_s"] and esc is None and lane is None:
                    esc, near_s = self.escape(pts, wide, heading, now, half, goal_base), 0.0
            elif mode in ("go", "slow", "creep"):
                near_s = 0.0
            # 11-01 run_111·112: 사람이 0.45~0.6m에 서면 정지·출발·감속이 1~2초마다 바뀌어 wait_s·near_s가 계속 0으로 돌아가 25초 동안 안 비킴
            #  → '앞 block_dist 안이 막혀 제 속도로 못 가는 시간'을 따로 센다
            block_s = block_s + dt if (fmin < CFG["block_dist"] and v < CFG["trim_learn_v"]) else 0.0
            if CFG.get("lane_deg") is not None and not bypass and esc is None and max(wait_s, near_s, block_s) > CFG["bypass_after_s"]:
                bypass_until, wait_s, near_s, block_s = now + CFG["bypass_s"], 0.0, 0.0, 0.0
                esc = self.escape(pts, wide, heading, now, half, goal_base)   # 11-01 run_098·100: 코앞(0.2m)이면 ±50° 안이 다 막혀 못 비킴
                v, w, mode = 0.0, 0.0, "turn"                            #  → 원래 모델처럼 ±120° 중 가장 넓은 쪽으로 제자리에서 먼저 돌아선다
                print(f"{CFG['bypass_after_s']:.0f}초 넘게 막힘 → 장애물로 보고 옆으로 돌아감 ({CFG['bypass_s']:.0f}초)", flush=True)
            if len(floor) < CFG["min_floor_pts"]:
                v, w, mode, esc = 0.0, 0.0, "lifted", None
            if mode in ("go", "slow", "creep") and now - t_start < CFG["ramp_s"]:   # 11-01 run_093: 바닥 이음매·캐스터가 옆으로 선 채 바로 0.2m/s로 출발 → 32° 휘다 반대로 114° 튐
                v *= max(0.3, (now - t_start) / CFG["ramp_s"])              #  → 출발은 천천히 올려 캐스터가 먼저 바로 서게
            if time.time() - self.rig.gyro_wall > 0.5:                # 달리는 중 자이로가 끊기면 선다 (방향을 모르고 달리지 않게)
                v, w, mode = 0.0, 0.0, "no_gyro"
            stale = self.rig.stale()
            if stale:                                                  # 11-02: 어느 카메라든 영상이 멈추면 서고 다시 켠다 (예전엔 앞 카메라만)
                v, w, mode = 0.0, 0.0, "cam_stale"
                if now - last_restart > 3.0:
                    last_restart = now
                    for r_ in stale:
                        threading.Thread(target=self.rig.restart, args=(r_,), daemon=True).start()
            th_prev = None if th is None else heading + th             # 다음 판단 때 방향이 바뀐 정도를 잴 기준 — 출발 기준 각도로 기억
            #  (11-01: 차 기준 각도로 기억하면 차가 돌아도 같은 각도를 고집해 계속 꺾어 고리를 그렸다, run_076)
            imag = np.zeros((2, N, N, 3), np.uint8)
            if CFG.get("imagine", True) and esc is None and self.wm.state is not None:   # 모델이 상상한 1초·2초 뒤 (지금 고른 행동, 서 있으면 직진 후보로)
                try:
                    imag = self.wm.imagine(cands[0] if v == 0 else (v, w))
                except Exception:                                       # noqa: BLE001
                    pass
            w_send, boost, trim = rc.step(v, w, rate, dt)
            pwm = self.uno.drive(v, w_send, boost, trim)
            act = (v, w)
            cands3 = (cands + [(0.0, 0.0)] * 3)[:3]
            rec.append({"t": now, "bev": img, "imag": imag, "pose": (x, y, heading), "cmd": (v, w), "pwm": pwm, "rate": rate,
                        "w_send": trim, "risk": (risk + [0.0] * 3)[:3], "cand": cands3, "mode": mode, "fmin": fmin, "cv": (list(cvr) + [0.0] * 3)[:3],
                        "theta": th if th is not None else np.nan, "free": free, "nfloor": len(floor), "nmem": len(mem.pts),
                        "depth": {r: (d[0], (d[1][::2, ::2] * 1000).astype(np.uint16)) for r, d in dep.items()}})
            if len(rec) >= 50:
                save(run_dir, chunk, rec, thetas)
                rec, chunk = [], chunk + 1
            print(f"{now - t_start:5.1f}s {mode:9s} v={v:.2f} w={w:+.1f}(보냄 {w_send:+.1f}, 실제 {rate:+.2f}) 앞 {fmin:.2f}m "
                  f"방향 {math.degrees(th) if th is not None else float('nan'):+.0f}° 위험 {risk[0]:.2f} 차방향 {math.degrees(heading):+.0f}°", flush=True)
            time.sleep(max(0.0, next_t - time.time()))
        self.uno.send("S")
        self.run = False
        rc.save()
        print("배운 트림 (오른쪽 +, 왼쪽 −)", rc.trim, flush=True)
        if rec:
            save(run_dir, chunk, rec, thetas)
        print("주행 끝", run_dir, flush=True)

    def escape(self, pts, wide, heading, now, half, base=0.0, allow_back=True):
        """가장 넓게 빈 방향(±120°, 뒤는 카메라가 없어 제외)을 골라 그 각도까지 돈다. 코앞이 막혔으면 먼저 조금 뒤로."""
        fw = turn_free(pts, wide, half) if len(pts) else np.full(len(wide), 3.0)
        fw[np.abs(wide) > math.radians(CFG["escape_max_deg"])] = 0.0   # 11-02 run_134: 옆·뒤 0.3m는 카메라 사각 → '+120° 1.9m 빔'이 실제론 사물함 0.13m
        goal = math.atan2(math.sin(base - heading), math.cos(base - heading))   # 진행 방향 (지금 기준)
        # 11-02 run_145: 예전 점수(빈 거리 2m 상한 − 도는 각도·출발 방향 벌점)는 '왼쪽 0.6m'와 '오른쪽 1.2m'가 비슷해져 사물함 쪽으로 돌았다
        #  → 먼저 '어느 쪽이 더 넓은가'(45~90° 빈 거리 평균)로 좌우를 정하고, 그쪽에서 가장 빈 방향을 고른다
        lo = math.radians(60) if free_dist(pts, [0.0], half)[0] < CFG["need_free"] else math.radians(20)   # 앞이 막혔으면 60° 넘게
        room = {sd: float(np.mean(np.minimum(fw[(sd * wide >= math.radians(45))], 3.0))) for sd in (1, -1)}
        for sd in (1, -1):                                             # 옆 카메라가 까맣다 = 그쪽 코앞에 무언가 (측정 최소 거리 안) → 그쪽은 막힘으로
            if getattr(self, "side_blind", {}).get(sd):
                room[sd] = 0.0
                fw[sd * wide > 0] = 0.0
        sd = 1 if room[1] > room[-1] else -1
        cand = (sd * wide >= lo)
        score = np.where(cand, np.minimum(fw, 3.0) - 0.15 * np.abs(wide) / math.pi, -1e9)
        best = float(wide[int(np.argmax(score))])
        front = float(free_dist(pts, [0.0], half)[0])
        back = CFG["escape_back_s"] if (front < 0.25 and allow_back) else 0.0   # 코앞이면 먼저 조금 뒤로 (11-02: 끼어서 못 돌고 멈춤)
        if fw.max() < CFG["need_free"]:                                # 보이는 곳 어디에도 빈 길이 없으면 돌지 않는다 (벽을 향해 도는 것보다 낫다)
            best, back = 0.0, (CFG["escape_back_s"] if allow_back else 0.0)
        print(f"피하기: {math.degrees(best):+.0f}° 쪽 (그 방향 {fw[int(np.argmin(np.abs(wide - best)))]:.1f}m · 왼쪽 평균 {room[1]:.1f} / 오른쪽 {room[-1]:.1f}){' · 먼저 뒤로' if back else ''}", flush=True)
        return {"target": heading + best, "back_until": now + back, "until": now + back + CFG["escape_turn_max_s"], "pick_after_back": back > 0}

def save(run_dir, k, rec, thetas):
    roles = sorted({r for x in rec for r in x["depth"]})
    out = {"thetas": np.asarray(thetas)}
    for key in ("t", "bev", "imag", "pose", "cmd", "pwm", "rate", "w_send", "risk", "cand", "mode", "fmin", "theta", "free", "nfloor", "nmem", "cv"):
        out[key] = np.array([x[key] for x in rec])
    for r in roles:
        out[f"depth_{r}"] = np.stack([x["depth"][r][1] for x in rec if r in x["depth"]])
        out[f"depth_t_{r}"] = np.array([x["depth"][r][0] for x in rec if r in x["depth"]])
    np.savez(run_dir / f"chunk_{k:03d}.npz", **out)


# ---------- 점검 ----------
def check():
    rig = Rig()
    time.sleep(2.0)
    dep, _ = rig.latest()
    print("카메라:", {r: f"{d[1].shape} 유효 {np.mean(d[1] > 0):.0%}" for r, d in dep.items()})
    cal = rig.calibrate()
    for r, c in cal.items():
        if isinstance(c, dict):
            tilt = math.degrees(math.acos(min(1.0, np.array(c["R"])[2, 2])))
            print(f"  {r}: 바닥 위 높이 {c['h']:.3f}m · 기울기 {tilt:.1f}°")
    print(f"자이로 영점 {cal['gyro_bias']:+.4f} rad/s")
    for role, cam in rig.cams.items():                                     # 손으로 가리기 확인용: 0.3m 안 점 수
        if role in dep:
            near = np.sum((dep[role][1] > 0.05) & (dep[role][1] < 0.3))
            print(f"  {role} ({cam.serial}): 0.3m 안 점 {near}")
    print("차를 손으로 왼쪽(반시계)으로 90° 돌려 보세요 — 5초")
    _, y0 = rig.latest()
    time.sleep(5.0)
    _, y1 = rig.latest()
    print(f"회전 {math.degrees(y1 - y0):+.0f}° (왼쪽이면 + 약 90이어야 함)")
    dep, _ = rig.latest()
    obs, floor, img = rig.sense(dep, body_box())
    from PIL import Image
    Image.fromarray(np.kron(img, np.ones((6, 6, 1), np.uint8))).save(HERE / "check_bev.png")
    print(f"BEV 장애물 칸 {np.sum(img[..., 1] > 0)} · 바닥 칸 {np.sum(img[..., 2] > 0)} → check_bev.png")
    import wm_bev
    wm = wm_bev.Lookahead(Path(CFG["ckpt"]).expanduser(), samples=CFG["samples"])
    wm.reset()
    cands = candidates(CFG["vmax"])
    ts = []
    for _ in range(6):
        t0 = time.time()
        wm.observe(img, (0.0, 0.0))
        r = wm.risks(cands)
        ts.append(time.time() - t0)
    print(f"모델 판단 {np.median(ts[1:]) * 1000:.0f}ms · 후보 {len(cands)}개 · 직진 위험 {r[0][0]:.3f}")
    try:
        uno = Uno(CFG["port"], lambda: print("버튼 눌림"))
        uno.send("?")
        time.sleep(0.5)
        print("UNO 연결됨 — 10초 안에 리셋 버튼을 눌러 보세요")
        time.sleep(10)
    except Exception as e:                                                  # noqa: BLE001
        print("UNO 연결 실패:", e)


# ---------- 자체 검사 ----------
def selftest():
    # 1) 카메라 자세: 앞 카메라(바로 단 것)·왼쪽(뒤집어 단 것) 모두 바닥이 z≈0, 앞 1m 벽이 x≈1m에 찍혀야 한다
    for c, wall in (({"role": "front", "serial": "", "yaw_deg": 0, "back_from_bumper": 0.0, "left_of_center": 0.0,
                      "height": 0.15}, (AGV_FRONT + 1.0, 0.0)),
                    ({"role": "left", "serial": "", "yaw_deg": 90, "upside_down": True, "back_from_bumper": 0.1,
                      "left_of_center": 0.1, "height": 0.15}, (AGV_FRONT - 0.1, 0.1 + 1.0))):
        cam = Cam(c)
        cam.set_intrinsics(424, 240, 210.0, 210.0, 212.0, 120.0, 4)
        # 합성 깊이: 광학 좌표에서 바닥(카메라 0.15m 아래)과 1m 앞 벽
        rays = cam.rays
        up = (cam.base() @ np.eye(3))[2]                                     # 광학 → 몸 z(위) 성분
        down = -(rays @ up)                                                  # 광학 광선이 아래로 가는 정도
        fwd = rays[:, 2]
        t_floor = np.where(down > 1e-6, 0.15 / np.maximum(down, 1e-6), np.inf)
        t_wall = 1.0 / fwd
        d = np.minimum(t_floor, t_wall) * fwd                                # 깊이 = 광학 z
        dm = np.zeros((240, 424), np.float32)
        dm[::4, ::4] = d.reshape(dm[::4, ::4].shape)
        r = fit_floor(cam.body_points(dm))
        assert r and abs(r[1] - 0.15) < 0.01, r
        cam.R_tilt, cam.t[2] = r
        p = cam.car_points(dm)
        fl = p[np.abs(p[:, 2]) < 0.02]
        wl = p[p[:, 2] > 0.1]
        assert len(fl) > 100 and len(wl) > 100
        along = wl[:, 0] if c["yaw_deg"] == 0 else wl[:, 1]
        assert abs(np.median(along) - (wall[0] if c["yaw_deg"] == 0 else wall[1])) < 0.03, np.median(along)
    # 2) BEV 칸 배치: 앞 1m·왼쪽 0.5m 점 → 44 − 1/0.15 줄, 32 − 0.5/0.15 칸
    img = bev(np.array([[1.0, 0.5]]), np.zeros((0, 2)))
    assert img[int(np.floor(ROW0 - 1.0 / CELL)), int(np.floor(N / 2 - 0.5 / CELL)), 1] == 255
    # 3) 자기 움직임: 벽·기둥 점을 0.1m 앞으로 간 만큼 옮기면 dx ≈ 0.1
    rng = np.random.default_rng(0)
    wall = np.c_[rng.uniform(0, 4, 400), np.full(400, 1.0) + rng.normal(0, 0.01, 400)]
    posts = np.c_[rng.uniform(0.5, 3, 60), rng.uniform(-1, 1, 60)]
    pts = np.r_[wall, posts, np.c_[np.full(100, 3.0), rng.uniform(-1, 1, 100)]]
    dx, dy, src = ego_step(pts, pts - (0.1, 0.0), 0.0, 0.1)
    assert src == "scan" and abs(dx - 0.1) < 0.051 and abs(dy) < 0.051, (dx, dy, src)
    # 4) 후보 선택: 직진이 위험하면 도는 후보, 다 위험하면 정지, 목표가 왼쪽이면 왼쪽으로
    cands = candidates(0.3)
    risk = [0.5 if w == 0 else 0.01 for v, w in cands]
    v, w = choose(cands, risk, [0] * len(cands), 0.0, 0.05, False)
    assert v > 0 and w != 0
    assert choose(cands, [0.9] * len(cands), [0] * len(cands), 0.0, 0.05, False) == (0.0, 0.0)
    assert choose(cands, [0.0] * len(cands), [0] * len(cands), math.radians(-40), 0.05, False)[1] > 0
    # 5) 등속 예측: 1m 앞에서 왼쪽에서 오른쪽으로 1m/s로 가로지르는 사람 → 직진 위험 1, 정지 0
    tr = [{"pts": np.array([[AGV_FRONT + 0.35, 1.0]]), "v": np.array([0.0, -1.0]), "n": 5}]
    r = cv_risks(tr, [(0.3, 0.0), (0.0, 0.0)], (AGV_FRONT - 0.3, AGV_FRONT, 0.1))
    assert r == [1.0, 0.0], r
    # 6) 빈 방향: 앞 1m에 폭 0.4m 상자(왼쪽으로 치우침) → 직진은 막히고 오른쪽으로 비켜 감
    th = np.radians(np.arange(-60, 61, 5))
    box = np.array([(AGV_FRONT + 1.0 + a, b) for a in np.arange(0, 0.2, 0.05) for b in np.arange(-0.1, 0.3, 0.05)])
    fr = free_dist(box, th, 0.16)
    assert fr[12] < 1.05 and fr[0] > 2.5, fr                                  # 0° 막힘, −60° 빔
    h = pick_heading(fr, th, 0.0, 1.2)
    assert h is not None and h < 0, h                                         # 오른쪽(−)으로
    assert pick_heading(np.zeros(len(th)), th, 0.0, 0.6) is None              # 다 막히면 없음
    wall = np.array([(AGV_FRONT + 0.5, y) for y in np.arange(-2, 2, 0.005)])
    chair = np.array([(AGV_FRONT + 0.5 + a, b) for a in np.arange(0, 0.4, 0.05) for b in np.arange(-0.2, 0.2, 0.05)])
    person = np.array([(AGV_FRONT + 0.35 + a, b) for a in np.arange(0, 0.3, 0.03) for b in np.arange(-0.25, 0.25, 0.03)])
    assert wall_ahead(wall, 0.6) and not wall_ahead(chair, 0.6) and not wall_ahead(person, 0.6)
    # 7) 기억: 0.3m 앞으로 간 뒤에도 옆 점이 지금 기준으로 0.3m 뒤에 남아 있다
    m = Memory(3.0)
    m.update(np.array([[AGV_FRONT + 0.2, 0.3]]), (0.0, 0.0, 0.0), 0.0)
    lp = m.local((0.3, 0.0, 0.0))
    assert len(lp) == 1 and abs(lp[0, 0] - (AGV_FRONT - 0.1)) < 0.03, lp
    m.update(np.array([[AGV_FRONT + 0.4, 0.0]]), (0.3, 0.0, 0.0), 0.1)      # 앞 카메라 시야 안 점은 기억에서 안 꺼냄
    assert len(m.local((0.3, 0.0, 0.0))) == 1
    m.update(np.zeros((0, 2)), (0.3, 0.0, 0.0), 5.0)
    assert len(m.pts) == 0                                                    # 3초 지나면 잊음
    # 8) 트림: 직진 명령인데 오른쪽으로 돌면(rate −) 오른쪽 출력이 늘어난다 · 제자리 회전 보강이 쌓인다
    RateCtl.FILE = Path("/tmp/_trim_selftest.json")
    if RateCtl.FILE.exists():
        RateCtl.FILE.unlink()
    rcl = RateCtl()
    t0 = rcl.trim["fwd"]
    for _ in range(5):
        _, _, tr = rcl.step(0.2, 0.0, -0.8, 0.2)
    assert tr > t0 and (CFG["trim_ki"] == 0 or rcl.trim["fwd"] > t0), (t0, rcl.trim)   # 오른쪽으로 돌면 바로 보정(P) · 배우기는 11-02부터 끔
    for _ in range(5):
        _, b, _ = rcl.step(0.0, 0.8, 0.0, 0.2)
    assert b >= 30                                                           # 안 돌면 (두 번 연속부터) 출력 올림
    for _ in range(3):
        _, b2, _ = rcl.step(0.0, 0.8, 4.0, 0.2)
    assert b2 < b                                                            # 너무 빨리 돌면 내림
    class _U(Uno):
        def __init__(self): pass
        def send(self, line): pass
    u = _U()
    pw = u.drive(0.2, 0.0, 0.0, 20.0)
    assert min(pw) >= CFG["kick_pwm"] and pw[1] - pw[0] >= 35, pw           # 서 있다 출발: 처음엔 세게 밀되 좌우 차이는 그대로
    u.kick_until = 0.0
    pw = u.drive(0.2, 0.0, 0.0, 20.0)
    assert pw[1] - pw[0] >= 35, pw                                           # 달리는 중: 트림 오른쪽 +20 · 왼쪽 −20
    pw = u.drive(0.07, -0.35, 0.0, 0.0)
    assert pw[0] - pw[1] >= 10 and min(pw) >= CFG["pwm_floor"], pw           # 느릴 때도 꺾기(좌우 차이)가 살아 있고 두 바퀴 다 굴러야 함 (run_129·158)
    assert u.drive(0.0, 0.0) == [0, 0] and not u.moving                      # 서면 다음 출발 때 다시 민다
    u.moving, u.kick_until = True, 0.0
    for v_, w_, tr in ((0.021, -0.35, 5), (0.021, 0.35, 5), (0.015, 0.35, -5), (0.012, 0.0, 5)):   # 아주 느릴 때 튀지 않기
        pw = u.drive(v_, w_, 0.0, tr)
        assert max(pw) <= 140 and min(pw) >= 0, (v_, w_, tr, pw)
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")              # 지킴이가 띄우는 실제 주행 프로세스
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.check:
        check()
    elif "--run" in sys.argv:
        Car().loop()
    else:                                                       # 지킴이: 카메라 라이브러리가 프로그램째 죽여도(10-28 Segmentation fault) 3초 뒤 다시 켠다
        import subprocess
        while True:
            rc = subprocess.run(["python3", "car.py", "--run"], cwd=str(HERE)).returncode   # 같은 이름이라 pkill -f "python3 car.py" 로 함께 꺼진다
            print(f"주행 프로그램 종료(코드 {rc}) — 3초 뒤 다시 시작", flush=True)
            time.sleep(3)
