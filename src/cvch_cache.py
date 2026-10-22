"""v7 (10-21): 학습·평가 데이터의 R 채널(CvChan)을 미리 계산해 data/v7cv_cache/<폴더 이름>/epXXXXX.npy 로 저장 (병렬).
창고별 랙·벽 지도: data/maps/<창고>/grid_racks.npy + inspect.json. 학습 데이터 창고 = 에피소드 번호 // 10000 (1~8 → s001~s008, 9 → logistics),
처음 보는 창고 폴더(fc · s101 · s102)는 폴더 이름 그대로.
    python3 src/cvch_cache.py data/v5c/train data/v5c/unseen/fc data/v5c/unseen/s101 data/v5c/unseen/s102
"""
import json
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "isaac"))
import nav  # noqa: E402
import wm_bev  # noqa: E402

MAPS = Path(__file__).resolve().parent.parent / "data" / "maps"


@lru_cache(maxsize=None)
def gridmap(name):
    meta = json.loads((MAPS / name / "inspect.json").read_text())
    return nav.GridMap(np.load(MAPS / name / "grid_racks.npy"), meta["cell"], meta["x0"], meta["y0"])


def map_name(folder, ep):
    if folder in ("fc", "s101", "s102"):
        return folder
    k = ep // 10000
    return "logistics" if k == 9 else f"s{k:03d}"


def one(f):
    f = Path(f)
    out = wm_bev.CV_CACHE / f.parent.name / f"{f.stem}.npy"
    if out.exists():
        return 0
    z = np.load(f)
    cc = wm_bev.CvChan(gridmap(map_name(f.parent.name, int(f.stem[2:]))))
    R = np.stack([cc.step(z["bev"][t], z["est"][t]) for t in range(len(z["bev"]))])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, R)
    return len(R)


if __name__ == "__main__":
    files = [str(f) for d in sys.argv[1:] for f in sorted(Path(d).glob("ep*.npz"))]
    with Pool(10) as p:
        n = sum(p.imap_unordered(one, files, chunksize=4))
    print(f"에피소드 {len(files)} · 계산한 단계 {n}")
