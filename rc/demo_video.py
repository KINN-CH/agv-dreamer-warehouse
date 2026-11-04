#!/usr/bin/env python3
"""시연용 '차 안에서 일어나는 일' 영상 (11-02). 주행 기록 → 1920×1080 mp4.
큰 2D 지도 위에 차·0.35m 안전선·고른 길(2초)·움직이는 물체(속도 화살표와 2초 뒤 예상 위치),
옆에 드리머가 상상한 1·2초 뒤와 후보별 충돌 위험, 그 순간 '누가 왜' 줄이거나 섰는지 한 줄, 아래에 시간 막대.
움직이는 물체는 차와 같은 Tracker 코드로 기록을 다시 넣어 재현한다(같은 입력 → 같은 결과).

    python3 rc/demo_video.py <기록 폴더> [출력.mp4] [--phone 영상.MOV --offset 초]   # offset = 휴대폰 영상에서 주행 시작 시각
"""
import argparse
import glob
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import car                                                     # noqa: E402
from run_video import depth_rgb                                # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 1920, 1080
S = 9                                                          # 지도 1칸(15cm) = 9px → 576px
COL = {"go": (40, 160, 90), "slow": (230, 170, 0), "creep": (230, 170, 0), "wait": (220, 60, 60), "stop_near": (150, 30, 30),
       "stop_turn": (120, 80, 200), "turn": (120, 80, 200), "turned": (120, 80, 200), "arrived": (0, 84, 255)}


def load(run):
    Z = []
    for f in sorted(glob.glob(str(Path(run) / "chunk_*.npz"))):
        try:
            Z.append(np.load(f))
        except Exception:                                      # noqa: BLE001
            pass
    keys = [k for k in Z[0].files if k not in ("thetas",)]
    return {k: np.concatenate([z[k] for z in Z]) for k in keys}


def to_px(x, y, ox, oy):
    """차 기준 (앞 x, 왼 y) m → 지도 그림 좌표."""
    return ox + (car.N / 2 - y / car.CELL) * S, oy + (car.ROW0 - x / car.CELL) * S


HS = car.CFG.get("horizon", 10) * 0.2                          # 월드모델이 내다보는 시간(초)


def explain(r, k, ctrl, bypass_on):
    m, (v, w), risk, cv = r["mode"][k], r["cmd"][k], r["risk"][k], r["cv"][k] if "cv" in r else (0, 0, 0)
    tau = car.CFG["tau"]
    if m == "arrived":
        return "도착 — 출발 방향 앞의 넓은 벽", (0, 84, 255)
    if m == "stop_near":
        return f"비상 정지 — 앞 {car.CFG['stop_dist']:.2f}m 안 장애물 (월드모델이 놓침)", (150, 30, 30)
    if m in ("turn", "stop_turn"):
        return f"{car.CFG['bypass_after_s']:.0f}초 넘게 막힘 → 가장 넓은 빈 쪽으로 제자리 회전", (120, 80, 200)
    if m == "back":
        return "코앞이 막혀 먼저 조금 후진 → 넓은 쪽 다시 보기", (120, 80, 200)
    if m == "turned":
        return "빈 쪽으로 돌아섬 → 비켜 가기 시작", (120, 80, 200)
    if ctrl == "rule":
        if m == "wait":
            return "거리 규칙 — 앞 0.6m 안 → 정지", (220, 60, 60)
        if m == "slow":
            return "거리 규칙 — 앞 1.2m 안 → 반 속도", (230, 170, 0)
        return "거리 규칙 — 앞이 비어 직진", (40, 160, 90)
    if m in ("slow", "wait", "creep"):
        act = "반 속도" if m != "wait" else "정지"
        if cv[0] and risk[0] < tau:
            return f"등속 예측 — 움직이는 물체가 2초 안에 길과 겹침 → {act} (드리머 {risk[0]*100:.0f}%)", (220, 60, 60)
        if m == "wait" and risk[0] < tau:                       # 11-03: 세운 뒤 유지 (앞 bypass_near 안이 빌 때까지)
            return f"월드모델이 세운 뒤 — 앞 {car.CFG['bypass_near']:.1f}m 안에 아직 있음 → 계속 기다림 (드리머 {risk[0]*100:.0f}%)", (220, 60, 60)
        return f"월드모델 — {HS:.0f}초 뒤까지 상상: 충돌 위험 {risk[0]*100:.0f}% ≥ {tau*100:.0f}% → {act}", (220, 60, 60)
    if bypass_on:
        return f"비켜 가는 중 → 원래 방향으로 복귀 (드리머 {risk[0]*100:.0f}%)", (120, 80, 200)
    if v < 0.9 * car.CFG["vmax"]:
        return f"앞 빈 거리가 짧아 천천히 · 드리머 {risk[0]*100:.0f}% → 진행", (40, 160, 90)
    if risk[0] >= tau:                                          # 11-03: 한 칸만 넘음 → 다음 칸에서 한 번 더 확인
        return f"월드모델 — 충돌 위험 {risk[0]*100:.0f}% 한 번 넘음 → 0.2초 뒤 다시 확인 · 직진", (40, 160, 90)
    return f"월드모델 — {HS:.0f}초 안 충돌 위험 {math.floor(risk[0] * 1000) / 10:.1f}% < {tau*100:.0f}% → 직진", (40, 160, 90)   # 내림: 9.97%가 '10.0% < 10%'로 안 보이게


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--phone")
    ap.add_argument("--offset", type=float, default=0.0)
    a = ap.parse_args()
    r = load(a.run)
    ctrl = (Path(a.run) / "ctrl.txt").read_text().strip() if (Path(a.run) / "ctrl.txt").exists() else "wm"
    t = r["t"] - r["t"][0]
    n = len(t)
    # 움직이는 물체: 차와 같은 코드로 재현
    trk, movers = car.Tracker(), []
    for k in range(n):
        tr = trk.update(r["bev"][k], tuple(r["pose"][k]), t[k], r["rate"][k])
        movers.append([(x["pts"].mean(0), x["v"]) for x in tr
                       if np.hypot(*x["v"]) > car.CFG["cv_min_speed"] and x["n"] >= car.CFG["cv_min_n"]])
    turn_t = [t[k] for k in range(n) if r["mode"][k] == "turned"]
    out = a.out or str(Path(a.run).with_name(Path(a.run).name + "_demo.mp4"))
    big, mid, small = (ImageFont.truetype(FONT, s) for s in (40, 28, 22))
    with tempfile.TemporaryDirectory() as td:
        for k in range(n):
            im = Image.new("RGB", (W, H), (248, 248, 248))
            dr = ImageDraw.Draw(im)
            dr.text((24, 14), "차 안에서 일어나는 일", fill=(20, 20, 20), font=big)
            dr.text((440, 26), {"wm": "월드모델 + 등속 예측", "wm_only": "월드모델만 (등속 예측 끔)", "rule": "비교: 거리 규칙", "collect": "데이터 수집 (판단 끔)"}.get(ctrl, ctrl), fill=(0, 84, 255) if ctrl == "wm" else (200, 40, 40), font=mid)
            dr.text((1760, 26), f"{t[k]:5.1f}초", fill=(20, 20, 20), font=mid)
            # 깊이 3대
            for i, role in enumerate(("left", "front", "right")):
                key = "depth_" + role
                if key in r and k < len(r[key]):
                    d = r[key][k] if role == "front" else r[key][k][::-1, ::-1]
                    im.paste(Image.fromarray(depth_rgb(d)).resize((300, 170)), (24 + i * 310, 120))
                dr.text((28 + i * 310, 90), {"left": "왼쪽 깊이", "front": "앞 깊이", "right": "오른쪽 깊이"}[role], fill=(40, 40, 40), font=small)
            # 큰 2D 지도
            ox, oy = 24, 330
            bev = r["bev"][k].copy()
            bv = Image.fromarray(bev).resize((car.N * S, car.N * S), Image.NEAREST)
            im.paste(bv, (ox, oy))
            dr.text((ox, oy - 34), "지금 2D 지도 (초록 = 장애물 · 파랑 = 바닥)", fill=(40, 40, 40), font=small)
            # 차 몸체·안전선
            bx = car.body_box()
            p0, p1 = to_px(bx[1], bx[2], ox, oy), to_px(bx[0], -bx[2], ox, oy)
            dr.rectangle((p0[0], p0[1], p1[0], p1[1]), outline=(255, 255, 0), width=3)
            s0, s1 = to_px(bx[1] + car.CFG["stop_dist"], bx[2], ox, oy), to_px(bx[1] + car.CFG["stop_dist"], -bx[2], ox, oy)
            dr.line((s0[0], s0[1], s1[0], s1[1]), fill=(255, 80, 80), width=2)
            # 고른 행동의 2초 길
            v, w = r["cmd"][k]
            colr = COL.get(str(r["mode"][k]), (200, 200, 200))
            if v > 0.01:
                pts = [to_px(x, y, ox, oy) for x, y, _ in car.arc(v, w)]
                pts = [to_px(0, 0, ox, oy)] + pts
                dr.line(sum(([p[0], p[1]] for p in pts), []), fill=colr, width=6)
            # 움직이는 물체: 지금 위치 · 속도 · 2초 뒤 예상
            hit = "cv" in r and r["cv"][k][0] > 0
            for c, vel in movers[k]:
                p = to_px(c[0], c[1], ox, oy)
                q = to_px(c[0] + vel[0] * 2, c[1] + vel[1] * 2, ox, oy)
                cc = (255, 60, 60) if hit else (255, 140, 0)
                dr.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), outline=cc, width=4)
                dr.line((p[0], p[1], q[0], q[1]), fill=cc, width=4)
                dr.ellipse((q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7), outline=cc, width=2)
            dr.text((ox, oy + car.N * S + 6), "노랑 = 차 · 빨간 선 = 0.35m 안전선 · 굵은 선 = 고른 길(2초) · 주황 원·화살표 = 움직이는 물체와 2초 뒤 예상 위치",
                    fill=(70, 70, 70), font=small)
            # 상상
            x0 = 640
            dr.text((x0, 300), "월드모델이 상상한 미래 (고른 행동으로)", fill=(0, 84, 255), font=mid)
            if "imag" in r:
                for j, lab in enumerate(("1초 뒤", "2초 뒤")):
                    f = r["imag"][k][j]
                    if f.any():
                        im.paste(Image.fromarray(f).resize((300, 300), Image.NEAREST), (x0 + j * 320, 350))
                    dr.text((x0 + j * 320, 655), lab, fill=(0, 84, 255), font=small)
            # 후보별 위험
            y0 = 720
            dr.text((x0, y0), f"후보별 {HS:.0f}초 안 충돌 위험 (월드모델) · 기준 {car.CFG['tau'] * 100:.0f}%", fill=(40, 40, 40), font=mid)
            for j, ((cv_, cw), p) in enumerate(zip(r["cand"][k], r["risk"][k])):
                yy = y0 + 50 + j * 46
                lab = "정지" if cv_ == 0 else ("제 속도" if j == 0 else "반 속도") + f" {cv_:.2f}m/s"
                sel = abs(cv_ - v) < 1e-3 and abs(cw - w) < 1e-3
                dr.text((x0, yy), lab, fill=(0, 84, 255) if sel else (60, 60, 60), font=small)
                L = int(min(1.0, p / 0.3) * 420)
                dr.rectangle((x0 + 200, yy + 4, x0 + 200 + L, yy + 32), fill=(220, 60, 60) if p >= car.CFG["tau"] else (60, 160, 90))
                tx = x0 + 200 + int(car.CFG["tau"] / 0.3 * 420)
                dr.line((tx, yy, tx, yy + 36), fill=(0, 0, 0), width=2)
                dr.text((x0 + 640, yy), f"{p * 100:.1f}%", fill=(60, 60, 60), font=small)
                if "cv" in r and r["cv"][k][j] > 0 and cv_ > 0:
                    dr.text((x0 + 730, yy), "등속 예측: 겹침", fill=(220, 60, 60), font=small)
            # 상태
            x1 = 1500
            for i, (lab, val) in enumerate((("속도", f"{v:.2f} m/s"), ("회전", f"{w:+.2f} rad/s"), ("앞 장애물", f"{r['fmin'][k]:.2f} m"),
                                            ("차 방향", f"{math.degrees(r['pose'][k][2]):+.0f}°"), ("움직이는 물체", f"{len(movers[k])}개"))):
                dr.text((x1, 330 + i * 46), lab, fill=(90, 90, 90), font=small)
                dr.text((x1 + 160, 326 + i * 46), val, fill=(20, 20, 20), font=mid)
            # 왜 (한 줄)
            byp = any(0 <= t[k] - tt <= car.CFG.get("bypass_s", 10) for tt in turn_t)
            why, wc = explain(r, k, ctrl, byp)
            dr.rectangle((0, 960, W, 1020), fill=(255, 255, 255))
            dr.text((24, 966), "판단: " + why, fill=wc, font=big)
            # 시간 막대
            for j in range(n):
                xx = 24 + int(j / n * (W - 48))
                dr.line((xx, 1030, xx, 1062), fill=COL.get(str(r["mode"][j]), (200, 200, 200)), width=max(1, (W - 48) // n + 1))
            cx = 24 + int(k / n * (W - 48))
            dr.polygon([(cx - 8, 1068), (cx + 8, 1068), (cx, 1058)], fill=(0, 0, 0))
            im.save(f"{td}/{k:05d}.png")
        fps = n / max(t[-1], 1e-3)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i", f"{td}/%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-r", "30", out], check=True)
    print(out, n, "장면")
    if a.phone:                                                # 휴대폰 영상과 나란히 (위: 휴대폰, 아래: 내부) — 주행 시작 = 휴대폰 offset초
        both = out.replace(".mp4", "_with_phone.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a.offset:.2f}", "-t", f"{t[-1]:.2f}", "-i", a.phone, "-i", out,
                        "-filter_complex", "[0:v]scale=-2:540,pad=1920:540:(ow-iw)/2:0:color=black[p];[1:v]scale=1920:-2,crop=1920:540:0:300[q];[p][q]vstack",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-an", both], check=True)
        print(both)


if __name__ == "__main__":
    main()


def render_ppt(run, phone, offset, t0, t1, out, title="실제 차량 시연"):
    """발표용 (11-02): 왼쪽 큰 휴대폰 영상 + 오른쪽 차가 본 2D 지도(고른 길·움직이는 물체)·상상 1·2초 뒤 + 아래 후보별 위험·'판단:' 한 줄·시간 막대.
    offset = 휴대폰 영상에서 기록 0초가 되는 시각(초). t0~t1 = 기록 기준 구간."""
    r = load(run)
    ctrl = (Path(run) / "ctrl.txt").read_text().strip() if (Path(run) / "ctrl.txt").exists() else "wm"
    t = r["t"] - r["t"][0]
    n = len(t)
    trk, movers = car.Tracker(), []
    for k in range(n):
        tr = trk.update(r["bev"][k], tuple(r["pose"][k]), t[k], r["rate"][k])
        movers.append([(x["pts"].mean(0), x["v"]) for x in tr if np.hypot(*x["v"]) > car.CFG["cv_min_speed"] and x["n"] >= car.CFG["cv_min_n"]])
    turn_t = [t[k] for k in range(n) if r["mode"][k] == "turned"]
    ks = [k for k in range(n) if t0 <= t[k] <= t1]
    big, mid, small = (ImageFont.truetype(FONT, s) for s in (44, 30, 24))
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{offset + t0:.2f}", "-t", f"{t1 - t0 + 1:.2f}", "-i", phone,
                        "-vf", "fps=10,scale=1152:648", f"{td}/p_%05d.jpg"], check=True)
        for i, k in enumerate(ks):
            im = Image.new("RGB", (W, H), (250, 250, 250))
            dr = ImageDraw.Draw(im)
            dr.text((24, 14), title, fill=(20, 20, 20), font=big)
            dr.text((1180, 26), {"wm": "월드모델 + 등속 예측", "wm_only": "월드모델만 (등속 예측 끔)", "rule": "비교: 거리 규칙", "collect": "데이터 수집 (판단 끔)"}.get(ctrl, ctrl), fill=(0, 84, 255), font=mid)
            dr.text((1760, 26), f"{t[k]:5.1f}초", fill=(20, 20, 20), font=mid)
            pf = Path(td) / f"p_{min(int(round((t[k] - t0) * 10)) + 1, 99999):05d}.jpg"
            if pf.exists():
                im.paste(Image.open(pf), (24, 84))
            dr.text((28, 740), "휴대폰 촬영", fill=(90, 90, 90), font=small)
            # 오른쪽: 2D 지도
            S2, ox, oy = 9, 1200, 84
            im.paste(Image.fromarray(r["bev"][k]).resize((car.N * S2, car.N * S2), Image.NEAREST), (ox, oy))
            def px(x, y):
                return ox + (car.N / 2 - y / car.CELL) * S2, oy + (car.ROW0 - x / car.CELL) * S2
            bx = car.body_box()
            a0, a1 = px(bx[1], bx[2]), px(bx[0], -bx[2])
            dr.rectangle((a0[0], a0[1], a1[0], a1[1]), outline=(255, 255, 0), width=3)
            s0, s1 = px(bx[1] + car.CFG["stop_dist"], bx[2]), px(bx[1] + car.CFG["stop_dist"], -bx[2])
            dr.line((s0[0], s0[1], s1[0], s1[1]), fill=(255, 80, 80), width=2)
            v, w = r["cmd"][k]
            colr = COL.get(str(r["mode"][k]), (200, 200, 200))
            if v > 0.01:
                pts = [px(0, 0)] + [px(x, y) for x, y, _ in car.arc(v, w)]
                dr.line(sum(([p[0], p[1]] for p in pts), []), fill=colr, width=6)
            hit = "cv" in r and r["cv"][k][0] > 0
            for c, vel in movers[k]:
                p, q = px(c[0], c[1]), px(c[0] + vel[0] * 2, c[1] + vel[1] * 2)
                cc = (255, 60, 60) if hit else (255, 140, 0)
                dr.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), outline=cc, width=4)
                dr.line((p[0], p[1], q[0], q[1]), fill=cc, width=4)
            dr.text((ox, oy + car.N * S2 + 4), "차가 본 2D 지도 · 굵은 선 = 고른 길(2초)", fill=(70, 70, 70), font=small)
            # 상상
            dr.text((ox, 700), "월드모델이 상상한 1초 · 2초 뒤", fill=(0, 84, 255), font=small)
            if "imag" in r:
                for j in range(2):
                    f = r["imag"][k][j]
                    if f.any():
                        im.paste(Image.fromarray(f).resize((200, 200), Image.NEAREST), (ox + j * 215, 734))
            # 후보별 위험
            x0, y0 = 24, 780
            dr.text((x0, y0), f"후보별 {HS:.0f}초 안 충돌 위험 (월드모델) · 기준 {car.CFG['tau'] * 100:.0f}%", fill=(40, 40, 40), font=small)
            turning = str(r["mode"][k]) in ("turn", "back", "turned", "stop_turn")
            if turning:
                dr.text((x0, y0 + 40), "비켜 가는 동작 중 (규칙) — 다시 달리면 월드모델이 판단", fill=(120, 80, 200), font=small)
            for j, ((cv_, cw), p) in enumerate(zip(r["cand"][k], r["risk"][k]) if not turning else []):
                yy = y0 + 36 + j * 40
                lab = "정지" if cv_ == 0 else ("제 속도" if j == 0 else "반 속도")
                sel = abs(cv_ - v) < 1e-3 and abs(cw - w) < 1e-3
                dr.text((x0, yy), lab, fill=(0, 84, 255) if sel else (60, 60, 60), font=small)
                L = int(min(1.0, p / 0.3) * 600)
                dr.rectangle((x0 + 130, yy + 4, x0 + 130 + L, yy + 30), fill=(220, 60, 60) if p >= car.CFG["tau"] else (60, 160, 90))
                tx = x0 + 130 + int(car.CFG["tau"] / 0.3 * 600)
                dr.line((tx, yy, tx, yy + 34), fill=(0, 0, 0), width=2)
                dr.text((x0 + 750, yy), f"{p * 100:.1f}%", fill=(60, 60, 60), font=small)
            byp = any(0 <= t[k] - tt <= car.CFG.get("bypass_s", 10) for tt in turn_t)
            why, wc = explain(r, k, ctrl, byp)
            dr.rectangle((0, 960, W, 1024), fill=(255, 255, 255))
            dr.text((24, 966), "판단: " + why, fill=wc, font=big)
            for j in ks:
                xx = 24 + int((t[j] - t0) / max(t1 - t0, 1e-3) * (W - 48))
                dr.line((xx, 1034, xx, 1064), fill=COL.get(str(r["mode"][j]), (200, 200, 200)), width=max(2, (W - 48) // len(ks) + 1))
            cx = 24 + int((t[k] - t0) / max(t1 - t0, 1e-3) * (W - 48))
            dr.polygon([(cx - 8, 1072), (cx + 8, 1072), (cx, 1062)], fill=(0, 0, 0))
            im.save(f"{td}/{i:05d}.png")
        fps = len(ks) / max(t[ks[-1]] - t[ks[0]], 1e-3)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.3f}", "-i", f"{td}/%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "30", out], check=True)
    print(out, len(ks), "장면")


def render_ppt_full(run, phone, offset, out, title="실제 차량 시연", fps=30, end=None):
    """발표용 부드러운 판 (11-02): 휴대폰 영상 전체를 30fps 그대로, 오른쪽·아래 판은 기록(0.2초)이 바뀔 때마다 갱신.
    offset = 휴대폰 영상에서 기록 0초가 되는 시각(초). end = 기록 기준 이 초에서 끝냄 (11-03, 아래 줄도 거기까지)."""
    r = load(run)
    ctrl = (Path(run) / "ctrl.txt").read_text().strip() if (Path(run) / "ctrl.txt").exists() else "wm"
    t = r["t"] - r["t"][0]
    n = len(t)
    T = t[-1] if end is None else min(end, t[-1])
    nshow = int(np.searchsorted(t, T, side="right"))
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", phone],
                               capture_output=True, text=True).stdout.strip())
    trk, movers = car.Tracker(), []
    for k in range(n):
        tr = trk.update(r["bev"][k], tuple(r["pose"][k]), t[k], r["rate"][k])
        movers.append([(x["pts"].mean(0), x["v"]) for x in tr if np.hypot(*x["v"]) > car.CFG["cv_min_speed"] and x["n"] >= car.CFG["cv_min_n"]])
    turn_t = [t[k] for k in range(n) if r["mode"][k] == "turned"]
    big, mid, small = (ImageFont.truetype(FONT, s) for s in (44, 30, 24))

    def panel(k, tr_now):
        im = Image.new("RGB", (W, H), (250, 250, 250))
        dr = ImageDraw.Draw(im)
        dr.text((24, 14), title, fill=(20, 20, 20), font=big)
        dr.text((1180, 26), {"wm": "월드모델 + 등속 예측", "wm_only": "월드모델만 (등속 예측 끔)", "rule": "비교: 거리 규칙", "collect": "데이터 수집 (판단 끔)"}.get(ctrl, ctrl), fill=(0, 84, 255), font=mid)
        dr.text((28, 740), "휴대폰 촬영", fill=(90, 90, 90), font=small)
        if k is None:                                          # 버튼 누르기 전
            dr.text((1200, 300), "주행 시작 전", fill=(90, 90, 90), font=mid)
            dr.text((24, 966), "판단: (주행 시작 전)", fill=(90, 90, 90), font=big)
            return im
        S2, ox, oy = 9, 1200, 84
        im.paste(Image.fromarray(r["bev"][k]).resize((car.N * S2, car.N * S2), Image.NEAREST), (ox, oy))

        def px(x, y):
            return ox + (car.N / 2 - y / car.CELL) * S2, oy + (car.ROW0 - x / car.CELL) * S2
        bx = car.body_box()
        a0, a1 = px(bx[1], bx[2]), px(bx[0], -bx[2])
        dr.rectangle((a0[0], a0[1], a1[0], a1[1]), outline=(255, 255, 0), width=3)
        s0, s1 = px(bx[1] + car.CFG["stop_dist"], bx[2]), px(bx[1] + car.CFG["stop_dist"], -bx[2])
        dr.line((s0[0], s0[1], s1[0], s1[1]), fill=(255, 80, 80), width=2)
        v, w = r["cmd"][k]
        if v > 0.01:
            pts = [px(0, 0)] + [px(x, y) for x, y, _ in car.arc(v, w)]
            dr.line(sum(([p[0], p[1]] for p in pts), []), fill=COL.get(str(r["mode"][k]), (200, 200, 200)), width=6)
        hit = "cv" in r and r["cv"][k][0] > 0
        for c, vel in movers[k]:
            p, q = px(c[0], c[1]), px(c[0] + vel[0] * 2, c[1] + vel[1] * 2)
            cc = (255, 60, 60) if hit else (255, 140, 0)
            dr.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), outline=cc, width=4)
            dr.line((p[0], p[1], q[0], q[1]), fill=cc, width=4)
        dr.text((ox, oy + car.N * S2 + 4), "차가 본 2D 지도 · 굵은 선 = 고른 길(2초)", fill=(70, 70, 70), font=small)
        dr.text((ox, 700), "월드모델이 상상한 1초 · 2초 뒤", fill=(0, 84, 255), font=small)
        if "imag" in r:
            for j in range(2):
                f = r["imag"][k][j]
                if f.any():
                    im.paste(Image.fromarray(f).resize((200, 200), Image.NEAREST), (ox + j * 215, 734))
        x0, y0 = 24, 780
        dr.text((x0, y0), f"후보별 {HS:.0f}초 안 충돌 위험 (월드모델) · 기준 {car.CFG['tau'] * 100:.0f}%", fill=(40, 40, 40), font=small)
        turning = str(r["mode"][k]) in ("turn", "back", "turned", "stop_turn")
        if turning:
            dr.text((x0, y0 + 40), "비켜 가는 동작 중 (규칙) — 다시 달리면 월드모델이 판단", fill=(120, 80, 200), font=small)
        for j, ((cv_, cw), p) in enumerate(zip(r["cand"][k], r["risk"][k]) if not turning else []):
            yy = y0 + 36 + j * 40
            sel = abs(cv_ - v) < 1e-3 and abs(cw - w) < 1e-3
            dr.text((x0, yy), "정지" if cv_ == 0 else ("제 속도" if j == 0 else "반 속도"), fill=(0, 84, 255) if sel else (60, 60, 60), font=small)
            L = int(min(1.0, p / 0.3) * 600)
            dr.rectangle((x0 + 130, yy + 4, x0 + 130 + L, yy + 30), fill=(220, 60, 60) if p >= car.CFG["tau"] else (60, 160, 90))
            tx = x0 + 130 + int(car.CFG["tau"] / 0.3 * 600)
            dr.line((tx, yy, tx, yy + 34), fill=(0, 0, 0), width=2)
            dr.text((x0 + 750, yy), f"{p * 100:.1f}%", fill=(60, 60, 60), font=small)
        byp = any(0 <= t[k] - tt <= car.CFG.get("bypass_s", 10) for tt in turn_t)
        why, wc = explain(r, k, ctrl, byp)
        dr.rectangle((0, 960, W, 1024), fill=(255, 255, 255))
        dr.text((24, 966), "판단: " + why, fill=wc, font=big)
        for j in range(nshow):
            xx = 24 + int(t[j] / max(T, 1e-3) * (W - 48))
            dr.line((xx, 1034, xx, 1064), fill=COL.get(str(r["mode"][j]), (200, 200, 200)), width=max(2, (W - 48) // nshow + 1))
        return im

    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", phone] + ([] if end is None else ["-t", f"{offset + T:.2f}"]) +
                       ["-vf", f"fps={fps},scale=1152:648", f"{td}/p_%05d.jpg"], check=True)
        frames = sorted(Path(td).glob("p_*.jpg"))
        cache, last = {}, None
        for i, pf in enumerate(frames):
            tr_now = i / fps - offset
            k = int(np.searchsorted(t, tr_now, side="right") - 1) if tr_now >= 0 else None
            if k is not None and k >= n:
                k = n - 1
            if k not in cache:
                cache = {k: panel(k, tr_now)}
            im = cache[k].copy()
            im.paste(Image.open(pf), (24, 84))
            dr = ImageDraw.Draw(im)
            dr.text((1740, 26), f"{max(tr_now, 0):5.1f}초", fill=(20, 20, 20), font=mid)
            if k is not None:
                cx = 24 + int(min(max(tr_now, 0), T) / max(T, 1e-3) * (W - 48))
                dr.polygon([(cx - 8, 1072), (cx + 8, 1072), (cx, 1062)], fill=(0, 0, 0))
            im.save(f"{td}/{i:05d}.jpg", quality=92)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{td}/%05d.jpg", "-i", phone,
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-shortest", out], check=True)
    print(out, len(frames), "프레임", f"{dur:.1f}초")
