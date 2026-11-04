"""v6 시범 평가 (10-14): 체크포인트 하나의 충돌 예측 AUROC — 학습 창고 검증 vs 처음 보는 창고(FC·s101·s102).
모델이 학습한 입력(config.json: chan_off · motion)을 그대로 따른다. 파일은 쓰지 않는다.
    python3 src/eval_gen6.py <wm_N.pt> <학습 데이터 폴더> <처음 보는 창고 폴더들...>
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_bev  # noqa: E402

ck, train_dir, unseen = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
cfg = json.loads((ck.parent / "config.json").read_text())
wm_bev.CHAN_OFF, wm_bev.MOTION, wm_bev.CVCH = cfg.get("chan_off", ""), cfg.get("motion", False), cfg.get("cvch", False)
wm = wm_bev.build(cfg.get("ch", 3))
wm.load_state_dict(torch.load(ck, map_location=wm_bev.DEV))
wm.eval()
sets = {"학습 창고 검증": wm_bev.load(train_dir)["val"]}
for d in unseen:
    e = wm_bev.load(d)
    sets[d.name] = e["train"] + e["val"]
with torch.no_grad():
    for name, S in sets.items():
        r = wm_bev.evaluate(wm, S)
        print(f"{ck.parent.name}/{ck.name} | {name} {len(S)}편: AUROC {r['auroc']:.3f} (거리 기준 {r['auroc_near']:.3f}) · "
              f"충돌 직전 그대로 {r['p_actual_pos']:.2f} vs 멈춤 {r['p_stop_pos']:.2f} · 평소 {r['p_actual_neg']:.3f}", flush=True)
