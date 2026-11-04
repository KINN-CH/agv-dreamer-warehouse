#!/usr/bin/env python3
"""주행 기록 → 영상 (10-28). 0.2초마다 저장한 깊이 3장 · 2D 지도(BEV) · 후보별 위험 · 판단을 한 화면에 그려 mp4로.

    python3 rc/run_video.py <기록 폴더> [출력.mp4]     # 기록 폴더 = Xavier ~/rc/runs/run_NNN_* 를 가져온 것
"""
import glob
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 1280, 720


def depth_rgb(d, far=4000):
    """깊이(mm) → 색 (가까움 빨강 · 멂 파랑 · 값 없음 검정)."""
    x = np.clip(d.astype(np.float32) / far, 0, 1)
    rgb = np.stack([1 - x, 1 - np.abs(x - 0.5) * 2, x], -1)
    rgb[d == 0] = 0
    return (rgb * 255).astype(np.uint8)


def load(run):
    Z = []
    for f in sorted(glob.glob(str(Path(run) / "chunk_*.npz"))):
        try:
            Z.append(np.load(f))
        except Exception:                                       # noqa: BLE001 — 전원이 꺼지며 덜 써진 마지막 파일
            pass
    keys = [k for k in Z[0].files if k not in ("cands", "thetas")]
    return {k: np.concatenate([z[k] for z in Z]) for k in keys}, Z[0]["cands"] if "cands" in Z[0].files else None


def frame(r, k, cands, font, small, ctrl=None):
    im = Image.new("RGB", (W, H), (245, 245, 245))
    dr = ImageDraw.Draw(im)
    for i, role in enumerate(("left", "front", "right")):
        key = "depth_" + role
        if key in r and k < len(r[key]):
            d = r[key][k]
            if role != "front":
                d = d[::-1, ::-1]                               # 옆 카메라는 뒤집어 달렸다 → 바로 세워 보여 줌
            im.paste(Image.fromarray(depth_rgb(d)).resize((416, 236)), (10 + i * 423, 34))
        dr.text((14 + i * 423, 6), {"left": "왼쪽", "front": "앞", "right": "오른쪽"}[role] + " 깊이", fill=(30, 30, 30), font=small)
    bev = r["bev"][k].copy()
    bev[44, 32] = (255, 255, 0)                                 # 차 위치
    im.paste(Image.fromarray(bev).resize((300, 300), Image.NEAREST), (10, 300))
    dr.text((14, 278), "지금 2D 지도 (노랑 = 차)", fill=(30, 30, 30), font=small)
    if "imag" in r:                                             # 10-31: 월드모델이 상상한 1초·2초 뒤 (지금 고른 행동으로)
        for j, lab in enumerate(("상상: 1초 뒤", "상상: 2초 뒤")):
            f = r["imag"][k][j].copy()
            if f.any():
                f[44, 32] = (255, 255, 0)
            im.paste(Image.fromarray(f).resize((220, 220), Image.NEAREST), (330 + j * 235, 300))
            dr.text((334 + j * 235, 278), lab, fill=(0, 84, 255), font=small)
    x0, y0 = 330, 540                                           # 후보별 위험 막대
    dr.text((x0, 522), "2초 안 충돌 위험 (월드모델)", fill=(30, 30, 30), font=small)
    v, w = r["cmd"][k]
    cl = r["cand"][k] if "cand" in r else cands                   # 10-29부터: 판단마다 후보 3개 (고른 방향 · 그 절반 속도 · 정지)
    for j, ((cv, cw), p) in enumerate(zip(cl, r["risk"][k])):
        y = y0 + j * 30
        lab = "정지" if cv == 0 else f"{cv:.2f}m/s {'직진' if abs(cw) < 0.05 else ('왼' if cw > 0 else '오른')}"
        sel = abs(cv - v) < 1e-3 and abs(cw - w) < 1e-3
        dr.text((x0, y), lab, fill=(0, 84, 255) if sel else (60, 60, 60), font=small)
        L = int(min(1.0, p / 0.3) * 250)
        dr.rectangle((x0 + 150, y + 6, x0 + 150 + L, y + 24), fill=(220, 60, 60) if p >= 0.05 else (60, 160, 90))
        dr.text((x0 + 410, y), f"{p * 100:.1f}%", fill=(60, 60, 60), font=small)
    if "cv" in r and r["cv"][k][0]:                             # 11-01: 등속 예측(움직이는 물체가 2초 안에 길과 겹침)
        dr.text((x0, y0 + 95), "등속 예측: 움직이는 물체가 2초 안에 길과 겹침", fill=(220, 60, 60), font=small)
    t = r["t"][k] - r["t"][0]
    dr.text((960, 300), f"{t:5.1f}초", fill=(20, 20, 20), font=font)
    dr.text((960, 350), f"판단: {r['mode'][k]}", fill=(20, 20, 20), font=font)
    if ctrl:
        dr.text((1120, 300), "거리 규칙" if ctrl == "rule" else "월드모델", fill=(200, 40, 40) if ctrl == "rule" else (0, 84, 255), font=font)
    dr.text((960, 400), f"속도 {v:.2f} m/s", fill=(20, 20, 20), font=small)
    dr.text((960, 430), f"회전 {w:+.1f} rad/s", fill=(20, 20, 20), font=small)
    dr.text((960, 460), f"앞 장애물 {r['fmin'][k]:.2f} m", fill=(20, 20, 20), font=small)
    dr.text((960, 490), f"차 방향 {np.degrees(r['pose'][k][2]):+.0f}°", fill=(20, 20, 20), font=small)
    if "theta" in r:
        th = r["theta"][k]
        dr.text((960, 520), "고른 빈 방향 " + ("없음" if np.isnan(th) else f"{np.degrees(th):+.0f}°"), fill=(20, 20, 20), font=small)
        dr.text((960, 550), f"회전 명령 {r['cmd'][k][1]:+.2f} · 실제 {r['rate'][k]:+.2f} rad/s", fill=(20, 20, 20), font=small)
    return im


def main(run, out=None):
    r, cands = load(run)
    ctrl = (Path(run) / "ctrl.txt").read_text().strip() if (Path(run) / "ctrl.txt").exists() else None
    out = out or str(Path(run).with_suffix(".mp4"))
    font, small = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 20)
    with tempfile.TemporaryDirectory() as td:
        for k in range(len(r["t"])):
            frame(r, k, cands, font, small, ctrl).save(f"{td}/{k:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5", "-i", f"{td}/%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], check=True)
    print(out, len(r["t"]), "장면")


if __name__ == "__main__":
    main(*sys.argv[1:3])
