#!/usr/bin/env python3
"""물류창고 안전 월드모델 — AGV 센서로 만든 BEV + 행동(v, w)으로 앞으로 2초를 상상하고 충돌 확률을 낸다.

우리 학습의 요점: 범용 영상 모델(Cosmos)은 충돌을 본 적이 없어 충돌을 못 그렸다(0/50, 낙관 편향). 그래서 Isaac 시험장에서
충돌·아슬아슬한 장면을 일부러 많이 넣은 데이터(isaac/logistics.py --collect)로 처음부터 학습하고, 충돌을 '에피소드 종료'로
넣어 Dreamer(dreamerv3-torch WorldModel)의 종료 예측 머리(cont)가 곧 충돌 확률 머리가 되게 한다.

데이터: <data>/epNNNNN.npz — bev (L,64,64,3) uint8 (R 정적 지도, G 본 장애물, B 보인 바닥; AGV 중심·진행 방향 위),
        act (L,2) [v m/s, w rad/s; act[t] = t−1→t 구간 평균 명령, act[0] = 0], term (L,) 충돌한 마지막 칸. 5Hz.
검증: 에피소드 번호 % 10 == 0 (학습에 안 씀).
평가: 검증 에피소드의 각 시점 t에서 실제 다음 H칸(2초) 행동으로 상상 → 충돌 확률 = 1 − Π cont.
      정답 = 실제로 H칸 안에 충돌. AUROC + 같은 시점에 '멈춤'을 넣으면 확률이 내려가는지.
      비교 기준: '앞 통로의 가장 가까운 장애물 거리' (BEV G 채널만 보는 단순 규칙).

    python src/wm_bev.py --train --data ~/agv/logistics/wm_data --out ~/agv/wm_bev --steps 20000
    python src/wm_bev.py --eval  --data ~/agv/logistics/wm_data --out ~/agv/wm_bev
    python src/wm_bev.py --selftest
"""
import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import yaml

DV3 = Path(__file__).resolve().parent.parent / "third_party" / "dreamerv3-torch"
sys.path.insert(0, str(DV3))
sys.modules.setdefault("torch.utils.tensorboard", types.SimpleNamespace(SummaryWriter=None))   # 로그용, 안 씀
import models                                                     # noqa: E402  (dreamerv3-torch)

RES, T, B, H = 64, 24, 16, 10            # 화면, 학습 구간(4.8초), 배치, 상상 길이(2초)
CONT_SCALE, TERM_FRAC = 5.0, 0.5          # 충돌(종료) 손실 가중치, 충돌로 끝나는 구간을 뽑는 비율 (--cont-scale, --term-frac)
CHAN_OFF = ""                             # 끄는 BEV 채널 (--chan-off, 예 "R" 또는 "RB") — 입력·복원 모두 0으로
SEED = 0                                  # 학습 난수 (배치 뽑기·모델 시작값) — --seed
CV_CACHE = Path(__file__).resolve().parent.parent / "data" / "v7cv_cache"
CVCH = False                              # v7: R 채널 = 등속 추적으로 그린 움직이는 물체의 0.2~2초 뒤 위치 (--cvch) — 물리 예측을 입력으로
MOTION = False                            # v6: R 채널 = 0.2초 전 장애물(G)을 AGV 움직임만큼 옮긴 것 (--motion) — 움직임을 한 장에서 보이게
IMG_SCALE = 1.0                           # 화면 복원 손실 가중치 (--img-scale) — 꽉 찬 v5 BEV는 화면 손실이 v4의 10~30배라 충돌 신호를 묻는다
VAL_MAX = 10 ** 9                         # 학습 중 검증 에피소드 수 상한 (--val-max; v5 = 100)
CAMS, BEV_MARGIN = 1, 0.15                 # 데이터의 깊이 카메라 수, BEV 초록을 지운 지도 둘레 (--cams, --bev-margin; v5 = 3, 0)
CH = 3                                    # 입력 채널: 3 = BEV(깊이)만, 6 = BEV + 앞 카메라 RGB (--rgb, RGB-D)
ACT_SCALE = np.array([1.0, 1.2], np.float32)   # v, w를 대략 −1~1로
BEV_ROW0, BEV_CELL = 44, 0.15            # isaac/nav.py와 같음 — AGV 기준점 줄, 칸 크기
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
SAVE_EVERY = 2000                         # 검증·저장 간격 (--save-every; 11-02 실제 데이터 이어 학습은 250 — 시범에서 2000스텝 좋고 3000스텝 나빠짐)
INIT = None                               # 이어 학습할 가중치 (--init, 예 v5c를 RC카 데이터로 이어 학습)
EXTRA_CFG = {}                            # config.json에 함께 적을 값 (--body-front: 기준점 → 앞면, RC카 0.15 · 창고 AGV 0.398)


def load(data: Path):
    eps = {"train": [], "val": []}
    for f in sorted(data.glob("ep*.npz")):
        try:                                      # 수집 중이면 마지막 파일이 덜 써졌을 수 있다
            z = np.load(f)
            e = {"ep": int(f.stem[2:]), "bev": z["bev"], "act": (z["act"] / ACT_SCALE).astype(np.float32),
                 "term": z["term"].astype(np.float32)}
            e["img"] = np.concatenate([z["bev"], z["rgb"]], -1) if CH == 6 else chan_off(z["bev"], CHAN_OFF)   # 모델 입력
            if MOTION:
                e["img"] = with_motion(e["img"], z["bev"], z["est"])
            if CVCH:                                  # 미리 계산해 둔 R 채널 (src/cvch_cache.py — 창고별 랙·벽 지도 사용)
                e["img"] = np.array(e["img"], copy=True)
                e["img"][..., 0] = np.load(CV_CACHE / data.name / f"{f.stem}.npy")
        except Exception:                         # noqa: BLE001
            continue
        eps["val" if e["ep"] % 10 == 0 else "train"].append(e)
    return eps


def warp_prev(prev_g, pose0, pose1):
    """0.2초 전 장애물 칸(64×64, 그때 AGV 기준)을 지금 AGV 기준으로 옮긴다 — 지금 칸마다 그때 어느 칸이었나를 찾아 가져옴."""
    fwd = (BEV_ROW0 - np.arange(RES)[:, None] - 0.5) * BEV_CELL
    left = (RES / 2 - np.arange(RES)[None, :] - 0.5) * BEV_CELL
    x1, y1, h1 = pose1
    X = x1 + math.cos(h1) * fwd - math.sin(h1) * left
    Y = y1 + math.sin(h1) * fwd + math.cos(h1) * left
    x0, y0, h0 = pose0
    dx, dy = X - x0, Y - y0
    f0, l0 = math.cos(h0) * dx + math.sin(h0) * dy, -math.sin(h0) * dx + math.cos(h0) * dy
    r, q = np.floor(BEV_ROW0 - f0 / BEV_CELL).astype(int), np.floor(RES / 2 - l0 / BEV_CELL).astype(int)
    ok = (r >= 0) & (r < RES) & (q >= 0) & (q < RES)
    out = np.zeros((RES, RES), np.uint8)
    out[ok] = prev_g[r[ok], q[ok]]
    return out


def with_motion(img, bev, est):
    """R 채널 = 0.2초 전 G를 지금 기준으로 옮긴 것 (첫 칸은 0). img는 이미 R을 끈 모델 입력."""
    img = np.array(img, copy=True)
    img[0, ..., 0] = 0
    for t in range(1, len(bev)):
        img[t, ..., 0] = warp_prev(bev[t - 1][..., 1], est[t - 1], est[t])
    return img


class CvChan:
    """v7 모델 결합 (10-21): 2D 지도만으로 움직이는 물체를 등속 추적해 0.2~2초 뒤 위치를 그린 채널 (학습·주행 같은 코드).
    움직이는 물체 후보 = 장애물 칸 중 (AGV가 아는 랙·벽 지도에서 0.3m 밖) 그리고 (1초 전 같은 자리(±1칸)에 없던 것).
    주행 때 등속 기준선이 지도에 확정된 정지물을 빼는 것과 같은 이유. 이 칸들을 nav.Tracker로 묶어 속도를 잰 뒤,
    0.2초 간격 미래 위치를 지금 AGV 기준 지도에 찍는다 — 가까운 미래일수록 밝게 (0.2초 255 → 2.0초 25)."""
    LAG, HOR, VMIN, NMIN, AGE = 5, 10, 0.2, 3, 3       # 덩어리 3칸 이상 · 3번 이상 이어진 것만 (시야 끝 깜빡이는 한 칸 잡음 제외)

    def __init__(self, static=None):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "isaac"))
        import nav
        self.trk, self.hist, self.k, self.static = nav.Tracker(), [], 0, static      # static = nav.GridMap (랙·벽 지도) 또는 None

    def _world(self, mask, x, y, c_, s_):
        r, c = np.nonzero(mask)
        fwd, left = (BEV_ROW0 - r - 0.5) * BEV_CELL, (RES / 2 - c - 0.5) * BEV_CELL
        P = np.c_[x + c_ * fwd - s_ * left, y + s_ * fwd + c_ * left]
        q = np.floor(P / BEV_CELL).astype(np.int64) + (1 << 20)
        return P, (q[:, 0] << 21) | q[:, 1]

    def step(self, bev, pose):
        x, y, h = (float(v) for v in pose)
        c_, s_ = math.cos(h), math.sin(h)
        bev = np.asarray(bev)
        P, key = self._world(bev[..., 1] > 0, x, y, c_, s_)
        moving = np.ones(len(key), bool)
        if self.static is not None:                               # 지도에 있는 랙·벽 0.3m 안 = 정지물
            m = self.static
            i, j = ((P[:, 1] - m.y0) / m.cell).astype(int), ((P[:, 0] - m.x0) / m.cell).astype(int)
            ok = (i >= 0) & (i < m.occ.shape[0]) & (j >= 0) & (j < m.occ.shape[1])
            near = np.ones(len(P), bool)
            near[ok] = m.dist[i[ok], j[ok]] < 0.3
            moving &= ~near
        if len(self.hist) == self.LAG:                            # 1초 전 같은 자리(±1칸)에 있던 것은 정지물
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    moving &= ~np.isin(key + (dx << 21) + dy, self.hist[0])
        else:
            moving[:] = False                                     # 처음 1초는 아직 모름
        self.hist = (self.hist + [key])[-self.LAG:]
        self.trk.update(self.k * 0.2, P[moving])
        self.k += 1
        out = np.zeros((RES, RES), np.uint8)
        for tr in self.trk.tracks:
            if np.hypot(*tr["v"]) <= self.VMIN or len(tr["pts"]) < self.NMIN or tr["n"] < self.AGE:
                continue
            for j in range(self.HOR, 0, -1):                       # 먼 미래부터 — 가까운 미래(밝음)가 덮어씀
                F = tr["pts"] + tr["v"] * 0.2 * j
                dx, dy = F[:, 0] - x, F[:, 1] - y
                rr = np.floor(BEV_ROW0 - (c_ * dx + s_ * dy) / BEV_CELL).astype(int)
                cc = np.floor(RES / 2 - (-s_ * dx + c_ * dy) / BEV_CELL).astype(int)
                ok = (rr >= 0) & (rr < RES) & (cc >= 0) & (cc < RES)
                out[rr[ok], cc[ok]] = np.maximum(out[rr[ok], cc[ok]], int(255 * (1 - (j - 1) / self.HOR)))
        return out


def with_cv(img, bev, est, static=None):
    """R 채널 = CvChan (에피소드 처음부터 차례로). img는 이미 R을 끈 모델 입력."""
    img, cc = np.array(img, copy=True), CvChan(static)
    for t in range(len(bev)):
        img[t, ..., 0] = cc.step(bev[t], est[t])
    return img


def chan_off(bev, off):
    """BEV 채널 끄기 (R 지도·G 장애물·B 바닥 중 off에 든 것을 0으로)."""
    if not off:
        return bev
    bev = np.array(bev, copy=True)
    for k, c in enumerate("RGB"):
        if c in off:
            bev[..., k] = 0
    return bev


def batch(eps, rng):
    """길이 T 구간 B개. 충돌 에피소드는 절반 확률로 충돌로 끝나는 구간을 뽑는다 (충돌 칸이 드물어서)."""
    pool = [e for e in eps if len(e["bev"]) >= T]
    img = np.zeros((B, T, RES, RES, CH), np.uint8)
    act, term = np.zeros((B, T, 2), np.float32), np.zeros((B, T), np.float32)
    for b in range(B):
        e = pool[rng.integers(len(pool))]
        L = len(e["bev"])
        s = L - T if e["term"][-1] and rng.random() < TERM_FRAC else int(rng.integers(0, L - T + 1))
        img[b], act[b], term[b] = e["img"][s:s + T], e["act"][s:s + T], e["term"][s:s + T]
    is_first = np.zeros((B, T), np.float32)
    is_first[:, 0] = 1
    return {"image": img, "action": act, "is_first": is_first, "is_terminal": term}


def config():
    cfg = yaml.safe_load((DV3 / "configs.yaml").read_text())["defaults"]
    for k, v in cfg.items():                      # PyYAML은 '1e-4'를 글자로 읽는다
        if isinstance(v, str):
            try:
                cfg[k] = float(v)
            except ValueError:
                pass
    cfg.update(device=DEV, compile=False, precision=32, num_actions=2, grad_heads=["decoder", "cont"],
               size=[RES, RES], batch_size=B, batch_length=T)
    cfg["cont_head"] = dict(cfg["cont_head"], loss_scale=CONT_SCALE)   # 충돌 칸이 드물어 종료 손실을 키운다
    return types.SimpleNamespace(**cfg)


def build(ch=None):
    obs = types.SimpleNamespace(spaces={"image": types.SimpleNamespace(shape=(RES, RES, ch or CH))})
    wm = models.WorldModel(obs, None, 0, config()).to(DEV)
    del wm.heads["reward"]                        # 보상은 없다 — 화면 예측 + 충돌(종료) 예측만
    wm._scales["image"] = IMG_SCALE
    return wm


@torch.no_grad()
def episode_risk(wm, e, fut=None):
    """에피소드 e의 각 시점 t에서 다음 H칸 행동(fut 없으면 실제 행동, 모자라면 마지막 행동 반복)으로 상상.
    반환 (L, H) 칸별 충돌 확률, (L, H, 64, 64, 3) 상상 화면은 따로 imagine_frames로."""
    L = len(e["bev"])
    data = wm.preprocess({"image": e["img"][None], "action": e["act"][None],
                          "is_first": np.r_[1.0, np.zeros(L - 1)][None].astype(np.float32),
                          "is_terminal": np.zeros((1, L), np.float32)})
    post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
    init = {k: v[0] for k, v in post.items()}                     # (L, ...) — 시점마다 하나씩, 배치로 상상
    if fut is None:
        pad = np.concatenate([e["act"], np.repeat(e["act"][-1:], H, 0)])
        fut = np.stack([pad[t + 1:t + 1 + H] for t in range(L)])
    prior = wm.dynamics.imagine_with_action(torch.tensor(fut, dtype=torch.float32, device=DEV), init)
    cont = wm.heads["cont"](wm.dynamics.get_feat(prior)).mean.squeeze(-1)
    return (1 - cont).cpu().numpy(), prior


def p_hit(p):
    """칸별 충돌 확률 (…, H) → H칸 안에 한 번이라도 충돌할 확률."""
    return 1 - np.prod(1 - p, axis=-1)


def near_score(bev):
    """비교 기준: 앞 통로(좌우 0.8m, 앞 0~4m)에서 가장 가까운 장애물(G) 거리 → 가까울수록 높은 점수."""
    fwd = (BEV_ROW0 - np.arange(RES)[:, None] - 0.5) * BEV_CELL
    left = (RES / 2 - np.arange(RES)[None, :] - 0.5) * BEV_CELL
    zone = (fwd > 0) & (fwd < 4) & (np.abs(left) < 0.8)
    out = []
    for b in bev:
        d = np.hypot(fwd, left)[zone & (b[..., 1] > 0)]
        out.append(-(d.min() if len(d) else 9.0))
    return np.array(out)


def auroc(score, label):
    """순위로 계산한 AUROC (동점 무시)."""
    r = np.empty(len(score))
    r[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def platt(score, label):
    """1차원 로지스틱 보정 P(충돌) = σ(a·logit(p) + b) — 충돌을 강조해 배운 확률이 높게 나오는 것을 검증 정답에 맞춘다."""
    p = np.clip(np.asarray(score, float), 1e-4, 1 - 1e-4)
    x, y, ab = np.log(p / (1 - p)), np.asarray(label, float), np.array([1.0, 0.0])

    def nll(c):
        z = c[0] * x + c[1]
        return float((np.logaddexp(0, z) - y * z).sum())
    for _ in range(100):                                           # 뉴턴법 + 보폭 줄이기 (그냥 뉴턴은 진동·발산한다)
        q = 0.5 * (1 + np.tanh(0.5 * (ab[0] * x + ab[1])))
        w = q * (1 - q) + 1e-9
        g = np.array([((q - y) * x).sum(), (q - y).sum()])
        hm = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]])
        step, t, f0 = np.linalg.solve(hm + 1e-6 * np.eye(2), g), 1.0, nll(ab)
        while nll(ab - t * step) > f0 and t > 1e-6:
            t /= 2
        ab = ab - t * step
        if np.abs(t * step).max() < 1e-8:
            break
    return [float(ab[0]), float(ab[1])]


def calibrated(p, calib):
    if calib is None:
        return np.asarray(p)
    q = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-(calib[0] * np.log(q / (1 - q)) + calib[1])))


def evaluate(wm, val):
    """검증 에피소드 전체: 실제 행동 상상 AUROC, 단순 기준 AUROC, 충돌 직전(2초 안) 시점에서 실제 vs 멈춤 확률."""
    scores, near, labels, p_act, p_stop = [], [], [], [], []
    for e in val:
        L, hit = len(e["bev"]), bool(e["term"][-1])
        p, _ = episode_risk(wm, e)
        ps, _ = episode_risk(wm, e, np.zeros((L, H, 2), np.float32))
        nz = near_score(e["bev"])
        for t in range(1, L - 1):
            if hit:
                lab = (L - 1 - t) <= H
            elif t <= L - 1 - H:
                lab = False
            else:
                continue                                          # 미래가 잘려 정답을 모름
            scores.append(p_hit(p[t]))
            near.append(nz[t])
            labels.append(lab)
            if lab:
                p_act.append(p_hit(p[t]))
                p_stop.append(p_hit(ps[t]))
    labels = np.array(labels)
    calib = platt(scores, labels) if labels.any() and (~labels).any() else None
    cs = calibrated(scores, calib)
    return {"auroc": auroc(np.array(scores), labels), "auroc_near": auroc(np.array(near), labels), "calib": calib,
            "cal_p_pos": float(cs[labels].mean()) if labels.any() else None,
            "cal_p_neg": float(cs[~labels].mean()) if (~labels).any() else None,
            "n_pos": int(labels.sum()), "n": len(labels),
            "p_actual_pos": float(np.mean(p_act)) if p_act else None, "p_stop_pos": float(np.mean(p_stop)) if p_stop else None,
            "p_actual_neg": float(np.mean(np.array(scores)[~labels])) if len(labels) else None}


def train(data: Path, out: Path, steps: int):
    eps = load(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"ch": CH, "cont_scale": CONT_SCALE, "term_frac": TERM_FRAC,
                                                 "cams": CAMS, "bev_margin": BEV_MARGIN, "img_scale": IMG_SCALE, "chan_off": CHAN_OFF,
                                                 "motion": MOTION, "cvch": CVCH, **EXTRA_CFG, **({"init": str(INIT)} if INIT else {})}))
    print(f"학습 {len(eps['train'])}편 (충돌 {int(sum(e['term'][-1] for e in eps['train']))}) · "
          f"검증 {len(eps['val'])}편 (충돌 {int(sum(e['term'][-1] for e in eps['val']))})", flush=True)
    torch.manual_seed(SEED)
    wm = build()
    if INIT:
        wm.load_state_dict(torch.load(INIT, map_location=DEV))
        print("이어 학습:", INIT, flush=True)
    rng, t0, log = np.random.default_rng(SEED), time.time(), []
    for step in range(1, steps + 1):
        _, _, m = wm._train(batch(eps["train"], rng))
        if step % 200 == 0:
            print(f"step {step}: 화면 {float(m['image_loss']):.1f} · 충돌 {float(m['cont_loss']):.4f} · KL {float(m['kl']):.2f}"
                  f" · {(time.time() - t0) / 60:.0f}분", flush=True)
        if step % SAVE_EVERY == 0 or step == steps:
            wm.eval()
            r = evaluate(wm, eps["val"][::max(1, len(eps["val"]) // VAL_MAX)][:VAL_MAX])   # 학습 중 검증은 고르게 VAL_MAX편 (시간 절약)
            wm.train()
            torch.save(wm.state_dict(), out / f"wm_{step}.pt")
            log.append({"step": step, **r})
            (out / "train_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
            print(f"  검증 {r} → wm_{step}.pt", flush=True)


def best(out: Path) -> Path:
    log = json.loads((out / "train_log.json").read_text())
    return out / f"wm_{max(log, key=lambda r: r['auroc'])['step']}.pt"


@torch.no_grad()
def show(wm, e, t, png: Path):
    """시점 t에서 세 줄 — 실제 다음 H칸 BEV / 실제 행동으로 상상 / 멈춤으로 상상. 줄마다 H칸 안 충돌 확률."""
    from PIL import Image, ImageDraw
    L = len(e["bev"])
    rows = []
    real = [e["bev"][k] if k < L else np.zeros((RES, RES, 3), np.uint8) for k in range(t + 1, t + 1 + H)]
    rows.append(("real future", real, 1.0 if e["term"][-1] and L - 1 - t <= H else 0.0))
    for name, fut in (("imagined: same action", None), ("imagined: stop", np.zeros((L, H, 2), np.float32))):
        p, prior = episode_risk(wm, e, fut)
        feat = wm.dynamics.get_feat({k: v[t:t + 1] for k, v in prior.items()})
        img = (wm.heads["decoder"](feat)["image"].mode()[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()   # BEV 부분
        rows.append((name, list(img), float(p_hit(p[t]))))
    z = 3
    W, Hh = H * RES * z + 160, len(rows) * (RES * z + 8)
    canvas = Image.new("RGB", (W, Hh), "white")
    dr = ImageDraw.Draw(canvas)
    for r, (name, frames, ph) in enumerate(rows):
        y0 = r * (RES * z + 8)
        dr.text((4, y0 + 4), f"{name}\nP(hit in 2s) {ph:.2f}", fill="black")      # 기본 글꼴은 한글이 안 나온다
        for k, f in enumerate(frames):
            canvas.paste(Image.fromarray(np.kron(f, np.ones((z, z, 1), np.uint8))), (160 + k * RES * z, y0))
    canvas.save(png)


class Lookahead:
    """주행 중 앞보기 (C): 5Hz로 BEV·직전 구간 행동을 넣어 상태를 갱신하고, 후보 (v, w)마다 2초를 samples번 상상해
    (충돌 위험 = H칸 안 충돌 확률, 충돌까지 기대 시간 s)를 낸다. isaac/nav.choose_speed가 이걸로 속도를 고른다."""

    def __init__(self, ckpt: Path, samples=8):
        cfg = ckpt.parent / "config.json"                         # 학습 때 입력 (없으면 v2 방식: BEV만·앞 카메라·지도로 거른 초록)
        cfg = json.loads(cfg.read_text()) if cfg.exists() else {}
        self.ch, self.cams, self.bev_margin = cfg.get("ch", 3), cfg.get("cams", 1), cfg.get("bev_margin", 0.15)
        self.chan_off = cfg.get("chan_off", "")
        self.motion, self.prev = cfg.get("motion", False), None    # v6: 0.2초 전 장애물 (G, 그때 위치)
        self.cvch, self.static = cfg.get("cvch", False), None     # v7: 등속 추적 미래 위치 채널 (주행 때 랙·벽 지도는 set_static으로)
        self.cc = CvChan() if self.cvch else None
        self.wm = build(self.ch)
        self.wm.load_state_dict(torch.load(ckpt, map_location=DEV))
        self.wm.eval()
        self.samples, self.state = samples, None
        log = ckpt.parent / "train_log.json"                     # 같은 단계의 검증 보정값이 있으면 쓴다
        rows = json.loads(log.read_text()) if log.exists() else []
        self.calib = next((r.get("calib") for r in rows if f"wm_{r['step']}.pt" == ckpt.name), None)

    def reset(self):
        self.state, self.prev = None, None
        self.cc = CvChan(self.static) if self.cvch else None

    def set_static(self, gridmap):
        self.static = gridmap
        self.cc = CvChan(self.static) if self.cvch else None

    @torch.no_grad()
    def observe(self, bev, act, rgb=None, pose=None):
        img = np.concatenate([bev, rgb], -1) if self.ch == 6 else chan_off(np.asarray(bev), self.chan_off)
        if self.motion:                                           # 학습과 같게: R = 0.2초 전 G를 지금 기준으로
            img = np.array(img, copy=True)
            img[..., 0] = warp_prev(self.prev[0], self.prev[1], pose) if (self.prev is not None and pose is not None) else 0
            self.prev = (np.asarray(bev)[..., 1].copy(), pose)
        if self.cvch:                                             # 학습과 같게: R = 등속 추적 미래 위치
            img = np.array(img, copy=True)
            img[..., 0] = self.cc.step(bev, pose)
        data = self.wm.preprocess({"image": img[None, None],
                                   "action": (np.asarray(act, np.float32) / ACT_SCALE)[None, None],
                                   "is_first": np.array([[float(self.state is None)]], np.float32),
                                   "is_terminal": np.zeros((1, 1), np.float32)})
        embed = self.wm.encoder(data)
        self.state, _ = self.wm.dynamics.obs_step(self.state, data["action"][:, 0], embed[:, 0], data["is_first"][:, 0])

    @torch.no_grad()
    def risks(self, cands):
        K, S = len(cands), self.samples
        init = {k: v.repeat_interleave(K * S, 0) for k, v in self.state.items()}
        c = np.asarray(cands, np.float32)                         # (K, 2) 후보마다 고정 행동, 또는 (K, H, 2) 후보마다 2초 행동열
        fut = np.repeat((c if c.ndim == 3 else np.repeat(c[:, None], H, 1)) / ACT_SCALE, S, 0)
        prior = self.wm.dynamics.imagine_with_action(torch.tensor(fut, device=DEV), init)
        p = (1 - self.wm.heads["cont"](self.wm.dynamics.get_feat(prior)).mean.squeeze(-1)).cpu().numpy().reshape(K, S, H)
        surv = np.cumprod(1 - p, axis=-1)
        first = p * np.concatenate([np.ones((K, S, 1)), surv[..., :-1]], -1)       # k칸에서 처음 충돌할 확률
        t_hit = (first * np.arange(1, H + 1) * 0.2).sum(-1) + surv[..., -1] * (H + 1) * 0.2
        risk = calibrated((1 - surv[..., -1]).mean(1), self.calib)
        return list(zip(np.atleast_1d(risk).tolist(), t_hit.mean(1).tolist()))


@torch.no_grad()
def _imagine(self, cand, steps=(4, 9)):
    """후보 행동 하나로 2초를 한 번 상상해, steps칸(기본 1초·2초 뒤) BEV를 그림 (len(steps), 64, 64, 3) uint8
    — 시연 화면용 '모델이 상상한 미래' (10-31). 그림은 고른 칸만 그려 계산을 줄인다."""
    init = {k: v[:1] for k, v in self.state.items()}
    fut = torch.tensor(np.repeat((np.asarray(cand, np.float32) / ACT_SCALE)[None, None], H, 1), device=DEV)
    prior = self.wm.dynamics.imagine_with_action(fut, init)
    feat = self.wm.dynamics.get_feat(prior)[:, list(steps)]
    img = self.wm.heads["decoder"](feat)["image"].mode()[0, ..., :3]
    return (img.clamp(0, 1) * 255).byte().cpu().numpy()


Lookahead.imagine = _imagine


class Ensemble:
    """v7: 따로 학습한 월드모델 여럿의 (보정된) 위험을 평균 — 같은 방법으로 학습해도 모델마다 멈춤·충돌 경향이 크게 달라서(v6 분석),
    한 번의 학습 결과에 기대지 않게 한다. 구성원마다 자기 입력 설정(움직임 채널 등)·보정값을 그대로 쓴다."""

    def __init__(self, ckpts, samples=8):
        self.members = [Lookahead(Path(c), samples) for c in ckpts]
        m0 = self.members[0]
        assert all((m.cams, m.bev_margin, m.ch) == (m0.cams, m0.bev_margin, m0.ch) for m in self.members), "구성원의 BEV 설정이 다름"
        self.ch, self.cams, self.bev_margin, self.state = m0.ch, m0.cams, m0.bev_margin, None

    def reset(self):
        for m in self.members:
            m.reset()
        self.state = None

    def observe(self, bev, act, rgb=None, pose=None):
        for m in self.members:
            m.observe(bev, act, rgb, pose=pose)
        self.state = self.members[0].state

    def risks(self, cands):
        R = np.array([m.risks(cands) for m in self.members])        # (구성원, 후보, 2)
        return [tuple(x) for x in R.mean(0).tolist()]


def look_from(path, samples=8):
    """--wm-ckpt: .pt 하나 = Lookahead · .txt (줄마다 .pt 경로) = Ensemble."""
    path = Path(path)
    if path.suffix == ".txt":
        return Ensemble([ln.strip() for ln in path.read_text().splitlines() if ln.strip()], samples)
    return Lookahead(path, samples)


def selftest():
    """데이터 없이: 가짜 에피소드 3편으로 배치·상상·평가가 모양대로 도는지, AUROC 계산이 맞는지."""
    g = np.zeros((RES, RES), np.uint8)
    g[20, 40] = 255
    assert warp_prev(g, (0, 0, 0), (0, 0, 0))[20, 40] == 255                         # 안 움직이면 그대로
    assert warp_prev(g, (0, 0, 0), (BEV_CELL, 0, 0))[21, 40] == 255                 # 0.15m 앞으로 가면 한 줄 가까워짐
    assert warp_prev(g, (0, 0, 0), (0, BEV_CELL, 0))[20, 41] == 255                 # 0.15m 왼쪽으로 가면 한 칸 오른쪽에 보임
    cc = CvChan()                                                  # v7: 정지 랙은 안 그리고, 오른쪽→왼쪽 1m/s로 지나는 사람은 앞쪽(왼쪽)에 그린다
    for k in range(12):
        b = np.zeros((RES, RES, 3), np.uint8)
        b[..., 2] = 255                                            # 보이는 바닥
        b[10:14, 5:9, 1], b[10:14, 5:9, 2] = 255, 0                # 랙 (안 움직임)
        b[20:22, 50 - k:52 - k, 1], b[20:22, 50 - k:52 - k, 2] = 255, 0   # 사람: 0.2초에 한 칸(0.15m) → 0.75m/s 왼쪽(열 감소)
        R = cc.step(b, (0.0, 0.0, 0.0))
    assert R[10:14, 5:9].max() == 0, "정지물에 미래 위치가 그려짐"
    assert R[19:23, 30:39].max() > 0 and R[19:23, 41:].max() == 0, "움직이는 방향 앞쪽에만 그려야 함"

    assert auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    cal = platt(np.r_[np.full(90, 0.5), np.full(10, 0.9)], np.r_[np.zeros(85), np.ones(5), np.zeros(5), np.ones(5)])
    cp = calibrated([0.5, 0.9], cal)
    assert abs(cp[0] - 5 / 90) < 0.01 and abs(cp[1] - 0.5) < 0.01, cp   # 보정 뒤 확률 = 실제 비율
    rng = np.random.default_rng(0)
    fake = [{"ep": k, "bev": rng.integers(0, 2, (30, RES, RES, 3)).astype(np.uint8) * 255,
             "img": rng.integers(0, 2, (30, RES, RES, CH)).astype(np.uint8) * 255,
             "act": rng.uniform(-1, 1, (30, 2)).astype(np.float32), "term": np.r_[np.zeros(29), k % 2].astype(np.float32)}
            for k in range(3)]
    wm = build()
    _, _, m = wm._train(batch(fake, rng))
    wm.eval()
    p, _ = episode_risk(wm, fake[1])
    assert p.shape == (30, H) and ((p >= 0) & (p <= 1)).all()
    r = evaluate(wm, fake)
    assert r["n_pos"] > 0 and 0 <= r["auroc"] <= 1, r
    out = Path("/tmp/wm_selftest")
    out.mkdir(exist_ok=True)
    torch.save(wm.state_dict(), out / "wm.pt")
    (out / "config.json").write_text(json.dumps({"ch": CH}))
    la = Lookahead(out / "wm.pt", samples=4)
    for k in range(3):
        la.observe(fake[0]["bev"][k], fake[0]["act"][k], np.zeros((RES, RES, 3), np.uint8))
    rk = la.risks([(1.0, 0.0), (0.0, 0.0), (-0.3, 0.0)])
    show(wm, fake[1], 10, out / "show.png")
    assert len(rk) == 3 and all(0 <= p <= 1 and 0 < t <= (H + 1) * 0.2 + 1e-6 for p, t in rk), rk
    print("selftest OK —", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--cont-scale", type=float, default=CONT_SCALE)
    ap.add_argument("--term-frac", type=float, default=TERM_FRAC)
    ap.add_argument("--rgb", action="store_true", help="RGB-D: BEV(깊이)에 앞 카메라 RGB를 더한 6채널 입력")
    ap.add_argument("--img-scale", type=float, default=1.0, help="화면 복원 손실 가중치 (기본 1)")
    ap.add_argument("--chan-off", default="", help="끌 BEV 채널: R(지도)·G(장애물)·B(바닥) 중 (예 R, RB)")
    ap.add_argument("--val-max", type=int, default=10 ** 9, help="학습 중 2,000스텝마다 검증할 에피소드 수 상한 (긴 v5 에피소드 = 100)")
    ap.add_argument("--cams", type=int, default=1, help="데이터의 깊이 카메라 수 (v5 = 3, 360°) — config.json에 적어 주행 때 같은 BEV를 만든다")
    ap.add_argument("--bev-margin", type=float, default=0.15, help="BEV 초록을 지도 몇 m 안에서 지웠나 (v5 = 0, 안 지움)")
    ap.add_argument("--seed", type=int, default=0, help="학습 난수 (같은 설정 다시 돌려 차이가 우연인지 볼 때)")
    ap.add_argument("--cvch", action="store_true", help="v7: R 채널에 등속 추적으로 그린 움직이는 물체의 2초 앞 위치")
    ap.add_argument("--motion", action="store_true", help="v6: R 채널에 0.2초 전 장애물(AGV 움직임만큼 옮김)")
    ap.add_argument("--init", type=Path, help="이 가중치에서 이어 학습")
    ap.add_argument("--save-every", type=int, default=2000, help="검증·저장 간격 (스텝)")
    ap.add_argument("--body-front", type=float, help="config.json에 적을 기준점→앞면 거리 (rc/car.py가 2D 지도에서 차 위치를 맞출 때)")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--show", type=int, nargs="*", help="검증 충돌 에피소드 몇 편을 그림으로 (충돌 1.4초 전 시점)")
    a = ap.parse_args()
    CONT_SCALE, TERM_FRAC = a.cont_scale, a.term_frac
    CAMS, BEV_MARGIN, VAL_MAX, IMG_SCALE, CHAN_OFF, MOTION, SEED, CVCH = a.cams, a.bev_margin, a.val_max, a.img_scale, a.chan_off, a.motion, a.seed, a.cvch
    if a.eval and (a.out.expanduser() / "config.json").exists():
        CHAN_OFF = json.loads((a.out.expanduser() / "config.json").read_text()).get("chan_off", "")
        MOTION = json.loads((a.out.expanduser() / "config.json").read_text()).get("motion", False)
        CVCH = json.loads((a.out.expanduser() / "config.json").read_text()).get("cvch", False)
    INIT = a.init.expanduser() if a.init else None
    SAVE_EVERY = a.save_every
    EXTRA_CFG = {"body_front": a.body_front} if a.body_front is not None else {}
    CH = 6 if a.rgb else 3
    if a.eval and (a.out.expanduser() / "config.json").exists():              # 평가는 학습 때 채널을 따른다
        CH = json.loads((a.out.expanduser() / "config.json").read_text())["ch"]
    if a.selftest:
        selftest()
    if a.train:
        train(a.data.expanduser(), a.out.expanduser(), a.steps)
    if a.eval:
        wm = build()
        wm.load_state_dict(torch.load(best(a.out.expanduser()), map_location=DEV))
        wm.eval()
        val = load(a.data.expanduser())["val"]
        r = evaluate(wm, val)
        (a.out.expanduser() / "eval.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        log_f = a.out.expanduser() / "train_log.json"            # 앞보기(Lookahead)가 이 보정값을 읽는다
        log = json.loads(log_f.read_text())
        for row in log:
            if f"wm_{row['step']}.pt" == best(a.out.expanduser()).name:
                row.update(r)
        log_f.write_text(json.dumps(log, indent=1, ensure_ascii=False))
        print(r, flush=True)
        hits = [e for e in val if e["term"][-1] and len(e["bev"]) > 12]
        for e in (hits[:a.show[0]] if a.show else []):
            show(wm, e, len(e["bev"]) - 8, a.out.expanduser() / f"show_ep{e['ep']:05d}.png")
