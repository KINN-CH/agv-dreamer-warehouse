"""평가 v2 집계 (10-15) — 0단계 보호 규약(고정 지연 50ms·반복별 난수 고정·출발 겹침 제거)으로 돌린 결과.
처음 보는 창고 5곳 × 장면 3종 × 반복 2회. 조건 = 폴더 이름 eval5_v2_<조건>_r<반복>_<종류> 에서 자동으로 읽는다.
기준 ① 충돌 없이 도착(150초)  ② 제시간 = 충돌 없이 (경로 길이 ÷ 0.7m/s + 10초) 안에 (final18.py와 같음).
충돌 나눔: 충돌 직전 0.5초 AGV 평균 속도 ≥ 0.1m/s → 'AGV가 움직이다', 아니면 '멈춘 채 받힘'."""
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

H = os.path.expanduser("~/agv")
ENVS = {"fc": f"{H}/fc", "s101": f"{H}/wh/s101", "s102": f"{H}/wh/s102", "s103": f"{H}/wh/s103", "s104": f"{H}/wh/s104"}
TYPES = ("traffic", "danger", "blocked")
FPS = 30


def plen(r):
    p = r.get("plan0") or []
    return sum(math.dist(a, b) for a, b in zip(p, p[1:]))


def ok(r):
    return bool(r.get("arrived")) and not r.get("contact")


def v_end(r, win=0.5):
    """충돌 직전 win초 AGV 평균 속도 — traj는 10프레임마다 + 마지막 프레임."""
    tr = r.get("traj") or []
    if len(tr) < 3:
        return 0.0
    F = round(r["time_s"] * FPS)
    j = max(0, min(len(tr) - 2, (F - int(win * FPS)) // 10))
    return math.dist(tr[j], tr[-1]) / max((F - 10 * j) / FPS, 1e-3)


rows = defaultdict(dict)                                            # (env, rep, ri, seed, type) → {조건: 결과}
dropped = {}
for env, d in ENVS.items():
    for f in glob.glob(f"{d}/eval5_v2_*/results.json"):
        m = re.match(r"eval5_v2_(.+)_r(\d)_(\w+)$", f.split("/")[-2])
        cond, rep, typ = m.groups()
        for s in json.load(open(f)):
            key = next(k for k in s if isinstance(s[k], dict) and "arrived" in s[k])
            rows[(env, int(rep), s["ri"], s["seed"], typ)][cond] = s[key]
            dropped[(env, s["ri"], s["seed"], typ)] = str(s.get("dropped", "0"))
CONDS = sorted({c for v in rows.values() for c in v}, key=lambda c: (c != "respond", c != "cv", c))
if len(sys.argv) > 1:                                               # 조건 고르기: python eval0_ana.py respond,cv,wm_v5c
    CONDS = [c for c in sys.argv[1].split(",") if c in CONDS]
full = {k: v for k, v in rows.items() if all(c in v for c in CONDS)}
print(f"조건 {CONDS} · 주행 단위(장면×반복) {len(rows)} · 모든 조건이 끝난 것 {len(full)}")


def line(S):
    out = []
    for c in CONDS:
        a = sum(ok(v[c]) for v in S)
        b = sum(ok(v[c]) and v[c]["time_s"] <= plen(v["respond"]) / 0.7 + 10 for v in S)
        hit = [v[c] for v in S if v[c].get("contact")]
        mv = sum(v_end(r) >= 0.1 for r in hit)
        st = sum(r.get("hit") == "static" for r in hit)
        to = sum(not v[c].get("arrived") and not v[c].get("contact") for v in S)
        out.append(f"{c}: 도착 {a}/{len(S)} 제시간 {b} · 충돌 {len(hit)} (움직이다 {mv}·멈춘 채 {len(hit) - mv} / 랙 {st}) 시간초과 {to}")
    return "\n   ".join(out)


def mcnemar(x, y, S, f=ok):
    b = sum(f(v[x]) and not f(v[y]) for v in S)
    c = sum(f(v[y]) and not f(v[x]) for v in S)
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, p


for typ in TYPES + ("전체",):
    S = [v for k, v in full.items() if typ == "전체" or k[4] == typ]
    if S:
        print(f"[{typ}]\n   {line(S)}")
S = list(full.values())
moving_hit = lambda r: not (r.get("contact") and v_end(r) >= 0.1)   # AGV 잘못 충돌이 없었나
for c in CONDS[1:]:
    for rep in (0, 1):
        Sr = [v for k, v in full.items() if k[1] == rep]
        if Sr:
            b, c_, p = mcnemar("respond", c, Sr)
            print(f"반복 {rep} 짝 비교 규칙 vs {c}: 규칙만 성공 {b} · {c}만 성공 {c_} · p = {p:.2g}")
    if S:
        b, c_, p = mcnemar("respond", c, S, moving_hit)
        print(f"   두 반복 합, 'AGV가 움직이다 충돌' 기준 규칙 vs {c}: 규칙만 없음 {b} · {c}만 없음 {c_} · p = {p:.2g} (반복은 독립 아님 — 참고)")
same = defaultdict(list)                                            # 같은 장면 두 반복이 같은 결과인가 (재현성)
for k, v in full.items():
    same[(k[0],) + k[2:]].append(v)
for c in CONDS:
    pr = [ok(a[c]) == ok(b_[c]) for a, b_ in (x for x in same.values() if len(x) == 2)]
    if pr:
        print(f"재현성 {c}: 두 반복 결과가 같은 장면 {sum(pr)}/{len(pr)}")
print("출발 겹침으로 물체를 뺀 장면:", sum(d != "0" for d in dropped.values()), "/", len(dropped))
